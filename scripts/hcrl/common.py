"""
Settings and helpers shared by the check of both models on the HCRL Car-Hacking dataset
(Seo, Song, Kim 2018), which is expected to be unpacked in data/hcrl_car_hacking/.

The check reuses the project's parser rules, scalers, models, trainer and metrics, but writes only to
data/processed/hcrl, src/models/hcrl and reports/hcrl, so it can never overwrite the weights or results
of the main pipeline.

Each of the four attack files ends with the same attack-free recording (891 068 frames, 482 s), recorded
on the day of the attacks after a pause of 22 s to 93 min. It is cut off and used as a separate set of
normal traffic, called "session" below.

HCRL_TRAIN selects the training data:
  normal_run (default)  normal_run_data.txt, recorded on another day (14.11.2016); the session
                        traffic becomes an extra test set without attacks,
  session               the session traffic, recorded on the day of the attacks like the thesis data;
                        normal_run_data becomes the extra test set.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config import DATA_DIR, REPORTS_DIR, SRC_DIR

VARIANT = os.environ.get("HCRL_TRAIN", "normal_run")
assert VARIANT in ("normal_run", "session"), VARIANT
# The HCRL training set is about six times smaller than in the main experiments, so 400 epochs mean
# about six times fewer optimiser steps. HCRL_EPOCHS=2400 gives roughly the same number of steps.
EPOCHS = int(os.environ.get("HCRL_EPOCHS", "400"))
RUN_NAME = VARIANT if EPOCHS == 400 else f"{VARIANT}_e{EPOCHS}"
HCRL_RAW_DIR = DATA_DIR / "hcrl_car_hacking"
HCRL_FEATURES_DIR = DATA_DIR / "processed" / "hcrl" / RUN_NAME
HCRL_MODELS_DIR = SRC_DIR / "models" / "hcrl" / RUN_NAME
HCRL_REPORTS_DIR = REPORTS_DIR / "hcrl" / RUN_NAME

NORMAL_FILE = HCRL_RAW_DIR / "normal_run_data" / "normal_run_data.txt"
ATTACK_FILES = {
    "dos": "DoS_dataset.csv",
    "fuzzy": "Fuzzy_dataset.csv",
    "gear": "gear_dataset.csv",
    "rpm": "RPM_dataset.csv",
}

# Copied from params.yaml rather than read from it, so a later change of the main experiments
# cannot silently change the results of this check.
SEQ_LEN = 64
SEQ_STEP = 5           # training
EVAL_STRIDE = 1        # threshold calibration and evaluation
HIDDEN_SIZE = 64
LATENT_DIM = 16
BATCH_SIZE = 4096
LEARNING_RATE = 0.001
SEED = 42
PERCENTILE = 99.9
PERSISTENCE_K = 10
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
IF_N_ESTIMATORS = 200

# The vehicle sends frames every few milliseconds, so a pause of over a second means that the recording
# was stopped. A window spanning such a break, or a delta_t measured across it, would describe traffic
# that never existed, which is why the data is split into segments here.
SEGMENT_GAP_S = 1.0

BYTE_COLS = [f"byte{i}" for i in range(1, 9)]
AE_WEIGHTS = HCRL_MODELS_DIR / f"ae_lstm_hcrl_h64_e{EPOCHS}.pth"
IF_MODEL = HCRL_MODELS_DIR / "isolation_forest_hcrl_n200_summary.pkl"
BYTES_SCALER = HCRL_MODELS_DIR / "bytes_scaler.pkl"
TIME_SCALER = HCRL_MODELS_DIR / "time_scaler.pkl"
FEATURE_COLUMNS = HCRL_MODELS_DIR / "feature_columns.json"
THRESHOLDS = HCRL_REPORTS_DIR / "thresholds.json"


def add_delta_t(df: pd.DataFrame) -> pd.DataFrame:
    """Same delta_t as in src/utils/raw_data_parser.py, but counted from zero again in every segment."""
    gaps = df["timestamp"].diff().to_numpy()
    df["segment"] = np.concatenate([[0], np.cumsum(gaps[1:] > SEGMENT_GAP_S)]).astype(np.int32)
    prev = df.groupby(["segment", "can_id"])["timestamp"].shift()
    df["delta_t"] = (df["timestamp"] - prev).fillna(0.0).round(6)
    return df


def segment_bounds(segment: np.ndarray) -> list[tuple[int, int]]:
    """Frame ranges [start, end) of consecutive segments."""
    cuts = np.flatnonzero(np.diff(segment)) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(segment)]])
    return list(zip(starts.tolist(), ends.tolist()))


def iforest_summary_features(x: np.ndarray, seq_len: int, stride: int, chunk: int = 20000) -> np.ndarray:
    """Same window features as extract_iforest_window_features in 'summary' mode, but for an array
    already in memory. std() over all windows at once needs a temporary copy of every window, which is
    too much for the larger HCRL files, so the windows are processed in chunks."""
    n_win = (len(x) - seq_len) // stride + 1
    if n_win <= 0:
        return np.empty((0, 4 * x.shape[1]), dtype=np.float32)
    out = np.empty((n_win, 4 * x.shape[1]), dtype=np.float32)
    for w0 in range(0, n_win, chunk):
        w1 = min(n_win, w0 + chunk)
        part = x[w0 * stride:(w1 - 1) * stride + seq_len]
        win = sliding_window_view(part, window_shape=seq_len, axis=0)[::stride]
        win = np.transpose(win, (0, 2, 1))
        out[w0:w1] = np.concatenate([win.mean(axis=1), win.std(axis=1), win.min(axis=1), win.max(axis=1)], axis=1)
    return out
