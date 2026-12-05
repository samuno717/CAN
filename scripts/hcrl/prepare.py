"""
Step 1 of the HCRL check: parse the dataset files and turn them into scaled feature vectors.

The training recording (HCRL_TRAIN, see common.py) is split chronologically 70/15/15 and the scalers
are fitted on the training part only, with the same functions as in the main pipeline. The other
attack-free recording and the four attack files (without their attack-free tail) are transformed with
these scalers and columns, as traffic the models have never seen. Frames flagged 'T' in the attack
files are labelled as attacks.

Run from the project root:  [HCRL_TRAIN=session] uv run python -m scripts.hcrl.prepare
"""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from scripts.hcrl.common import (
    ATTACK_FILES, BYTE_COLS, BYTES_SCALER, FEATURE_COLUMNS, HCRL_FEATURES_DIR, HCRL_MODELS_DIR,
    HCRL_RAW_DIR, NORMAL_FILE, TIME_SCALER, TRAIN_RATIO, VAL_RATIO, VARIANT, add_delta_t,
)
from src.utils.feature_prep.preprocess import preprocess_and_split
from src.utils.feature_prep.scale_features import scale_features, transform_attack_features

COLS = ["timestamp", "can_id"] + BYTE_COLS
ENC_COLS = ["timestamp", "delta_t", "can_id"] + BYTE_COLS


def parse_normal_txt(path) -> pd.DataFrame:
    # Line format: "Timestamp: 1479121434.850202  ID: 0350  000  DLC: 8  05 28 84 66 6d 00 00 a2"
    rows = []
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            t = line.split()
            if len(t) < 7 or t[0] != "Timestamp:":
                continue
            dlc = int(t[6])
            data = [int(b, 16) for b in t[7:7 + dlc]]
            if len(data) != dlc:  # the last line of the file is cut off
                continue
            rows.append([float(t[1]), int(t[3], 16)] + data + [0] * (8 - len(data)))
    return pd.DataFrame(rows, columns=COLS)


def parse_attack_csv(path) -> tuple[pd.DataFrame, np.ndarray]:
    # Line format: "timestamp,ID,DLC,b0,...,b(DLC-1),flag", where flag is R for a normal frame and T for
    # an injected one. The flag position depends on DLC, so the line cannot be read as a fixed-width CSV.
    rows, labels = [], []
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 4:
                continue
            dlc = int(p[2])
            data = [int(b, 16) for b in p[3:3 + dlc]]
            rows.append([float(p[0]), int(p[1], 16)] + data + [0] * (8 - len(data)))
            labels.append(1 if p[3 + dlc].strip() == "T" else 0)
    return pd.DataFrame(rows, columns=COLS), np.asarray(labels, dtype=np.int8)


def encode(df, known, bytes_scaler, time_scaler, feature_columns) -> np.ndarray:
    enc = df[ENC_COLS].copy()
    # Unknown IDs end up with an all-zero One-Hot part anyway. Mapping them to one placeholder first gives
    # the same result, but saves building about 2000 temporary dummy columns for the Fuzzy file.
    enc.loc[~enc["can_id"].isin(known), "can_id"] = -1
    feats = transform_attack_features(enc, bytes_scaler, time_scaler, feature_columns)
    assert list(feats.columns) == feature_columns
    return feats.to_numpy(dtype=np.float32)


def main():
    HCRL_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    HCRL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"variant": VARIANT}

    logger.info("Parsing attack files...")
    attacks, session, session_hash = {}, None, set()
    for scen, fname in ATTACK_FILES.items():
        df, labels = parse_attack_csv(HCRL_RAW_DIR / fname)
        # Done before encode() merges unknown IDs, so that delta_t is counted per real ID as in the main pipeline
        df = add_delta_t(df)
        assert df["segment"].max() == 1, f"{fname}: expected 2 segments"
        tail = df["segment"].to_numpy() == 1
        assert labels[tail].sum() == 0
        session_hash.add(hashlib.md5(df.loc[tail, COLS].to_numpy().tobytes()).hexdigest())
        if session is None:
            session = df.loc[tail, COLS].reset_index(drop=True)
        attacks[scen] = (df.loc[~tail].reset_index(drop=True), labels[~tail])
    # The tail is used once as a single test set, which only makes sense if all four copies are identical
    assert len(session_hash) == 1, "appended attack-free part differs between files"

    normal_run = parse_normal_txt(NORMAL_FILE)
    sources = {"normal_run": add_delta_t(normal_run), "session": add_delta_t(session)}
    train_src = sources[VARIANT]
    other_name = "session" if VARIANT == "normal_run" else "normal_run"
    other = sources[other_name]
    assert train_src["segment"].max() == 0 and other["segment"].max() == 0

    ts_train_src = train_src["timestamp"].to_numpy()
    df_train, df_val, df_test = preprocess_and_split(train_src[ENC_COLS], TRAIN_RATIO, VAL_RATIO)
    df_train, df_val, df_test, bytes_scaler, time_scaler = scale_features(df_train, df_val, df_test)
    feature_columns = list(df_train.columns)
    known = set(int(c.split("_")[-1]) for c in feature_columns if c.startswith("can_id_"))
    joblib.dump(bytes_scaler, BYTES_SCALER)
    joblib.dump(time_scaler, TIME_SCALER)
    json.dump(feature_columns, open(FEATURE_COLUMNS, "w", encoding="utf-8"), indent=2)
    for name, part in [("train", df_train), ("val", df_val), ("test", df_test)]:
        np.save(HCRL_FEATURES_DIR / f"normal_{name}.npy", part.to_numpy(dtype=np.float32))
    n_tr, n_va = len(df_train), len(df_val)
    np.save(HCRL_FEATURES_DIR / "normal_test_timestamps.npy", ts_train_src[n_tr + n_va:])
    summary["train_source"] = {
        "name": VARIANT, "frames": len(train_src), "seconds": float(ts_train_src[-1] - ts_train_src[0]),
        "ids": int(train_src["can_id"].nunique()), "num_features": len(feature_columns),
        "train_frames": n_tr, "val_frames": n_va, "test_frames": len(df_test),
        "max_delta_t_train_s": float(time_scaler.data_max_[0]),
    }
    logger.success(f"train source: {summary['train_source']}")

    np.save(HCRL_FEATURES_DIR / "other_benign_features.npy", encode(other, known, bytes_scaler, time_scaler, feature_columns))
    np.save(HCRL_FEATURES_DIR / "other_benign_timestamps.npy", other["timestamp"].to_numpy())
    summary["other_benign"] = {"name": other_name, "frames": len(other),
                               "seconds": float(other["timestamp"].iloc[-1] - other["timestamp"].iloc[0]),
                               "ids_unknown_to_model": int(len(set(other["can_id"].unique()) - known))}

    for scen, (df, labels) in attacks.items():
        np.save(HCRL_FEATURES_DIR / f"{scen}_features.npy", encode(df, known, bytes_scaler, time_scaler, feature_columns))
        np.save(HCRL_FEATURES_DIR / f"{scen}_labels.npy", labels)
        np.save(HCRL_FEATURES_DIR / f"{scen}_timestamps.npy", df["timestamp"].to_numpy())
        np.save(HCRL_FEATURES_DIR / f"{scen}_segments.npy", df["segment"].to_numpy())
        summary[scen] = {
            "frames": len(df), "attack_frames": int(labels.sum()),
            "seconds": float(df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]),
            "ids": int(df["can_id"].nunique()),
            "ids_unknown_to_model": int(len(set(df["can_id"].unique()) - known)),
            "attack_ids": sorted(f"{i:03X}" for i in df.loc[labels == 1, "can_id"].unique()[:5]),
        }
        logger.success(f"{scen}: {summary[scen]}")

    HCRL_FEATURES_DIR.joinpath("prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
