"""
Step 2 of the HCRL check: train AE-LSTM and Isolation Forest on the HCRL training part and set both
thresholds at the 99.9th percentile of the validation scores. Models, hyperparameters, trainer and
threshold rule are those of the main experiments, so that any difference in the results comes from
the data and not from the method.

Run from the project root:  uv run python -m scripts.hcrl.train [--skip-ae] [--skip-if]
"""
import json
import random
import sys

import numpy as np
import torch
from loguru import logger
from torch import nn

from scripts.hcrl.common import (
    AE_WEIGHTS, BATCH_SIZE, EPOCHS, EVAL_STRIDE, HCRL_FEATURES_DIR, HCRL_MODELS_DIR, HCRL_REPORTS_DIR,
    HIDDEN_SIZE, IF_MODEL, IF_N_ESTIMATORS, LATENT_DIM, LEARNING_RATE, PERCENTILE, SEED, SEQ_LEN, SEQ_STEP,
    THRESHOLDS, iforest_summary_features,
)
from src.models.ae_lstm import AELSTM
from src.models.isolation_forest import CANIsolationForest
from src.utils.evaluator import evaluate_model, load_sliding_windows
from src.utils.FastTensorDataLoader import FastTensorDataLoader
from src.utils.trainer import train_model


def set_seed(seed: int):  # same seeding as in scripts/dvc_stages/train.py
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    HCRL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HCRL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.exists() else {}
    train_path = HCRL_FEATURES_DIR / "normal_train.npy"
    val_path = HCRL_FEATURES_DIR / "normal_val.npy"
    num_features = np.load(train_path, mmap_mode="r").shape[1]

    if "--skip-ae" not in sys.argv:
        set_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"AE-LSTM training on {device}, num_features={num_features}")
        train_t = torch.from_numpy(np.load(train_path)).float().to(device)
        val_t = torch.from_numpy(np.load(val_path)).float().to(device)
        train_w = train_t.unfold(0, SEQ_LEN, SEQ_STEP).permute(0, 2, 1)
        val_w = val_t.unfold(0, SEQ_LEN, SEQ_STEP).permute(0, 2, 1).contiguous()
        logger.info(f"Train windows: {len(train_w):,} | val windows: {len(val_w):,}")
        model = AELSTM(num_features=num_features, hidden_size=HIDDEN_SIZE, latent_dim=LATENT_DIM,
                       sequence_length=SEQ_LEN).to(device)
        model, history = train_model(
            model=model,
            train_loader=FastTensorDataLoader(dataset_tensor=train_w, batch_size=BATCH_SIZE, shuffle=True),
            val_loader=FastTensorDataLoader(dataset_tensor=val_w, batch_size=BATCH_SIZE, shuffle=False),
            criterion=nn.MSELoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=LEARNING_RATE),
            epochs=EPOCHS, device=device, save_path=AE_WEIGHTS,
        )
        (HCRL_REPORTS_DIR / "ae_history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

        # Calibrated with the evaluation stride (1), as in scripts/dvc_stages/evaluate.py, so that the
        # percentile refers to the same kind of windows that are later scored
        model.load_state_dict(torch.load(AE_WEIGHTS, map_location=device))
        val_win = load_sliding_windows(val_path, SEQ_LEN, device, stride=EVAL_STRIDE)
        errors = evaluate_model(model, FastTensorDataLoader(dataset_tensor=val_win, batch_size=2048, shuffle=False), device)
        np.save(HCRL_FEATURES_DIR / "scores_ae_normal_val.npy", errors.astype(np.float32))
        thresholds["ae_lstm"] = {"threshold": float(np.percentile(errors, PERCENTILE)), "percentile": PERCENTILE,
                                 "val_windows": int(len(errors)), "val_mean": float(errors.mean())}
        logger.success(f"AE-LSTM threshold: {thresholds['ae_lstm']}")

    if "--skip-if" not in sys.argv:
        x_train = iforest_summary_features(np.load(train_path), SEQ_LEN, SEQ_STEP)
        iforest = CANIsolationForest(n_estimators=IF_N_ESTIMATORS, max_samples="auto", contamination="auto",
                                     max_features=1.0, random_state=SEED, n_jobs=-1, feature_mode="summary")
        iforest.fit(x_train)
        iforest.save(IF_MODEL)
        scores = iforest.score_windows(iforest_summary_features(np.load(val_path), SEQ_LEN, EVAL_STRIDE))
        np.save(HCRL_FEATURES_DIR / "scores_iforest_normal_val.npy", scores)
        thresholds["iforest"] = {"threshold": float(np.percentile(scores, PERCENTILE)), "percentile": PERCENTILE,
                                 "val_windows": int(len(scores)), "train_windows": int(len(x_train))}
        logger.success(f"IForest threshold: {thresholds['iforest']}")

    THRESHOLDS.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
