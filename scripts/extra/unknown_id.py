"""
Two extra checks outside the DVC pipeline. They write only to data/processed/extra and reports/extra,
so the pipeline's attack files and metrics stay untouched.

1. DoS with ID 0x000, which never occurs in the vehicle's traffic. Apart from the ID it is generated
   exactly like the 'dos' scenario from params.yaml, and both models are evaluated on it with the same
   weights, thresholds and k as in the thesis. The standard DoS with ID 0x002 goes through the same code
   as a sanity check and has to reproduce reports/metrics/*dos_metrics.json.
2. A rule that raises an alarm for every window containing a CAN ID absent from the training data.
   It needs no model, so it shows how much of the detection a simple whitelist would already provide,
   both on our scenarios and on the HCRL Car-Hacking files.

Run from the project root:  uv run python -m scripts.extra.unknown_id
"""
import json

import joblib
import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

from config import (
    BYTES_SCALER_PATH, DATA_DIR, FEATURE_COLUMNS_PATH, FEATURES_TEST_PATH, METRICS_DIR, PROCESSED_ATTACKS_DIR,
    RAW_DATA_DIR, REPORTS_DIR, TIME_SCALER_PATH, WEIGHTS_DIR,
)
from src.models.ae_lstm import AELSTM
from src.models.isolation_forest import CANIsolationForest, extract_iforest_window_features
from src.utils.attacks import inject_dos_df, load_test_raw_df, save_attack_dataset
from src.utils.evaluator import evaluate_model, load_sliding_windows
from src.utils.FastTensorDataLoader import FastTensorDataLoader
from src.utils.feature_prep.scale_features import transform_attack_features
from src.utils.metrics import align_window_labels, apply_persistence_filter, calculate_metrics
from src.utils.raw_data_parser import parse_can_data

OUT_DIR = DATA_DIR / "processed" / "extra"
REP_DIR = REPORTS_DIR / "extra"
cfg = OmegaConf.load("params.yaml")
SEQ = int(cfg.model.sequence_length)
K = int(cfg.detection.persistence_k)


def window_labels(labels):
    return (align_window_labels(labels, SEQ, 1) > 0).astype(np.int8)


def make_dos000():
    df = load_test_raw_df(RAW_DATA_DIR / cfg.parsing.raw_file, float(cfg.preprocessing.train_ratio),
                          float(cfg.preprocessing.val_ratio))
    d = cfg.attacks.dos
    df = inject_dos_df(df=df, start_row=int(d.start_row), dos_rows=int(d.duration_rows),
                       attack_payload_str=f"000#{d.payload_hex}", physical_delay=float(d.physical_delay))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path, lab_path = OUT_DIR / "dos000_attack.log", OUT_DIR / "dos000_labels.npy"
    save_attack_dataset(df, log_path=log_path, labels_path=lab_path)
    feats = transform_attack_features(parse_can_data(log_path), joblib.load(BYTES_SCALER_PATH),
                                      joblib.load(TIME_SCALER_PATH), json.load(open(FEATURE_COLUMNS_PATH)))
    np.save(OUT_DIR / "dos000_scaled.npy", feats.to_numpy(dtype=np.float32))
    return OUT_DIR / "dos000_scaled.npy", lab_path


def eval_models(feat_path, lab_path, name):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y = window_labels(np.load(lab_path))
    res = {}
    ae = AELSTM(num_features=int(cfg.model.num_features), hidden_size=int(cfg.model.hidden_size),
                latent_dim=int(cfg.model.latent_dim), sequence_length=SEQ).to(dev)
    ae.load_state_dict(torch.load(WEIGHTS_DIR / cfg.model.path, map_location=dev))
    win = load_sliding_windows(feat_path, SEQ, dev, stride=1)
    err = evaluate_model(ae, FastTensorDataLoader(dataset_tensor=win, batch_size=2048, shuffle=False), dev)
    thr_ae = json.load(open(METRICS_DIR / "threshold.json"))["threshold"]
    iforest = CANIsolationForest.load(WEIGHTS_DIR / cfg.iforest.path)
    sc_if = iforest.score_windows(extract_iforest_window_features(feat_path, SEQ, 1, str(cfg.iforest.feature_mode)))
    thr_if = json.load(open(METRICS_DIR / "iforest_threshold.json"))["threshold"]
    for model, sc, thr in [("ae_lstm", err, thr_ae), ("iforest", sc_if, thr_if)]:
        raw = (sc > thr).astype(np.int8)
        m = calculate_metrics(y, apply_persistence_filter(raw, K))
        res[model] = {"precision": m["precision"], "recall": m["recall"], "f1": m["f1_score"],
                      "fpr": m["false_positive_rate"], "f1_raw": calculate_metrics(y, raw)["f1_score"],
                      "median_score_attack": float(np.median(sc[y == 1])), "median_score_benign": float(np.median(sc[y == 0])),
                      "threshold": thr}
        logger.success(f"{name:8} {model:8} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1_score']:.3f} "
                       f"median score attack {np.median(sc[y == 1]):.4f} / benign {np.median(sc[y == 0]):.4f} (thr {thr:.4f})")
    return res


def whitelist(feat_path, labels, n_onehot_from=9):
    # Columns before n_onehot_from are delta_t and the data bytes. An ID unseen during training has no
    # One-Hot column of its own, so its frames are the ones with nothing set in the One-Hot part.
    x = np.load(feat_path, mmap_mode="r")
    unknown = (np.asarray(x[:, n_onehot_from:]).sum(axis=1) < 0.5).astype(np.int64)
    # Prefix sums give the number of such frames in every window without building the windows
    cs = np.concatenate([[0], np.cumsum(unknown)])
    n_win = len(unknown) - SEQ + 1
    alarm = ((cs[SEQ:SEQ + n_win] - cs[:n_win]) > 0).astype(np.int8)
    y = window_labels(labels) if labels is not None else np.zeros(n_win, np.int8)
    m = calculate_metrics(y, alarm)
    return {"frames_unknown_id": int(unknown.sum()), "windows": int(n_win), "attack_windows": int(y.sum()),
            "alarm_windows": int(alarm.sum()), "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1_score"], "fpr": m["false_positive_rate"], "false_positive_windows": int(m["false_positives"])}


def main():
    REP_DIR.mkdir(parents=True, exist_ok=True)
    out = {"models": {}, "whitelist": {}}
    feat000, lab000 = make_dos000()
    out["models"]["dos_0x002_sanity"] = eval_models(PROCESSED_ATTACKS_DIR / "dos_scaled.npy",
                                                    PROCESSED_ATTACKS_DIR / "dos_labels.npy", "dos002")
    out["models"]["dos_0x000"] = eval_models(feat000, lab000, "dos000")

    own = {"test_benign": (FEATURES_TEST_PATH, None), "dos_0x000": (feat000, np.load(lab000))}
    for s in ["dos", "replay", "payload", "frequency", "fuzzing", "suspension", "multi"]:
        own[s] = (PROCESSED_ATTACKS_DIR / f"{s}_scaled.npy", np.load(PROCESSED_ATTACKS_DIR / f"{s}_labels.npy"))
    for s, (fp, lab) in own.items():
        out["whitelist"][f"own_{s}"] = r = whitelist(fp, lab)
        logger.success(f"whitelist own {s:12} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FP windows={r['false_positive_windows']}")
    # The HCRL part is optional: it needs the features from scripts/hcrl/prepare.py
    hd = DATA_DIR / "processed" / "hcrl" / "normal_run"
    if hd.exists():
        hcrl = {"normal_test": (hd / "normal_test.npy", None), "other_benign": (hd / "other_benign_features.npy", None)}
        for s in ["dos", "fuzzy", "gear", "rpm"]:
            hcrl[s] = (hd / f"{s}_features.npy", np.load(hd / f"{s}_labels.npy"))
        for s, (fp, lab) in hcrl.items():
            out["whitelist"][f"hcrl_{s}"] = r = whitelist(fp, lab)
            logger.success(f"whitelist hcrl {s:12} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FP windows={r['false_positive_windows']}")
    (REP_DIR / "unknown_id.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
