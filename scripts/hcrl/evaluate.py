"""
Step 3 of the HCRL check: score every window of the attack-free test part and of the four attack files,
apply the threshold and the persistence filter, and compute the same measures as in the thesis:

  window measures   precision, recall, F1 and FPR; a window counts as an attack if it contains at least
                    one injected frame,
  attack episodes   injected frames less than 1 s apart form one episode; for each episode the script
                    records whether it was detected and after how long,
  false alarms      alarm onsets outside episodes, per hour of attack-free traffic.

Windows never cross a break in the recording, and the filter starts from scratch in every segment.
Scores are cached, so a change in the measures does not require scoring again; --rescore forces it.

Run from the project root:  uv run python -m scripts.hcrl.evaluate [--rescore]
"""
import csv
import json
import sys

import numpy as np
import torch
from loguru import logger

from scripts.hcrl.common import (
    AE_WEIGHTS, ATTACK_FILES, HCRL_FEATURES_DIR, HCRL_REPORTS_DIR, HIDDEN_SIZE, IF_MODEL, LATENT_DIM,
    PERSISTENCE_K, SEQ_LEN, THRESHOLDS, iforest_summary_features, segment_bounds,
)
from src.models.ae_lstm import AELSTM
from src.models.isolation_forest import CANIsolationForest
from src.utils.evaluator import evaluate_model
from src.utils.FastTensorDataLoader import FastTensorDataLoader
from src.utils.metrics import align_window_labels, apply_persistence_filter, calculate_metrics

EPISODE_GAP_S = 1.0


def load_scenario(scen):
    if scen in ("normal_test", "other_benign"):
        x = np.load(HCRL_FEATURES_DIR / ("normal_test.npy" if scen == "normal_test" else "other_benign_features.npy"))
        n = len(x)
        return x, np.zeros(n, np.int8), np.load(HCRL_FEATURES_DIR / f"{scen}_timestamps.npy"), np.zeros(n, np.int32)
    return (np.load(HCRL_FEATURES_DIR / f"{scen}_features.npy"), np.load(HCRL_FEATURES_DIR / f"{scen}_labels.npy"),
            np.load(HCRL_FEATURES_DIR / f"{scen}_timestamps.npy"), np.load(HCRL_FEATURES_DIR / f"{scen}_segments.npy"))


def score_scenario(scen, x, segments, ae, iforest, device):
    cache = HCRL_FEATURES_DIR / f"scores_{scen}.npz"
    if cache.exists() and "--rescore" not in sys.argv:
        d = np.load(cache)
        return d["start_idx"], d["ae"], d["iforest"]
    starts, ae_s, if_s = [], [], []
    for s0, s1 in segment_bounds(segments):
        if s1 - s0 < SEQ_LEN:
            continue
        seg = x[s0:s1]
        t = torch.from_numpy(seg).float().to(device)
        win = t.unfold(0, SEQ_LEN, 1).transpose(1, 2)
        ae_s.append(evaluate_model(ae, FastTensorDataLoader(dataset_tensor=win, batch_size=4096, shuffle=False), device))
        del t, win  # the attack files are scored segment by segment, so free GPU memory before the next one
        torch.cuda.empty_cache()
        if_s.append(iforest.score_windows(iforest_summary_features(seg, SEQ_LEN, 1)))
        starts.append(np.arange(s0, s1 - SEQ_LEN + 1))
    start_idx, ae_sc, if_sc = np.concatenate(starts), np.concatenate(ae_s).astype(np.float32), np.concatenate(if_s)
    np.savez(cache, start_idx=start_idx, ae=ae_sc, iforest=if_sc)
    return start_idx, ae_sc, if_sc


def find_episodes(labels, ts, segments):
    idx = np.flatnonzero(labels > 0)
    if idx.size == 0:
        return []
    brk = (np.diff(ts[idx]) > EPISODE_GAP_S) | (np.diff(segments[idx]) != 0)
    cuts = np.flatnonzero(brk) + 1
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, cuts)]


def evaluate(scen, model_name, scores, thr, start_idx, labels, ts, segments, k):
    end_idx = start_idx + SEQ_LEN - 1
    raw = (scores > thr).astype(np.int8)
    alarm = np.zeros_like(raw)
    win_seg = segments[start_idx]
    for a, b in segment_bounds(win_seg):
        alarm[a:b] = apply_persistence_filter(raw[a:b], k)
    y_true = (align_window_labels(labels, SEQ_LEN, 1)[start_idx] > 0).astype(np.int8)
    m_raw, m = calculate_metrics(y_true, raw), calculate_metrics(y_true, alarm)

    episodes = find_episodes(labels, ts, segments)
    in_event = np.zeros(len(alarm), dtype=bool)
    detected, delays_f, delays_ms = 0, [], []
    for e0, e1 in episodes:
        overlap = (end_idx >= e0) & (start_idx <= e1)
        pos = np.flatnonzero(overlap & (alarm == 1))
        if pos.size:
            detected += 1
            delays_f.append(int(end_idx[pos[0]] - e0))
            delays_ms.append(1000.0 * float(ts[end_idx[pos[0]]] - ts[e0]))
        # The filter waits for k exceeding windows in a row, so an alarm caused by the attack can start
        # up to k windows after its last frame. Same margin as in scripts/online/evaluate_online.py.
        in_event |= (end_idx >= e0) & (start_idx <= e1 + k)
    onsets = []
    for a, b in segment_bounds(win_seg):
        on = np.flatnonzero(np.diff(np.concatenate([[0], alarm[a:b]])) == 1) + a
        onsets.extend(on.tolist())
    fa = int(sum(1 for o in onsets if not in_event[o]))
    # Summed per segment: a break in the recording is not traffic and must not lower the false alarm rate
    covered = sum(float(ts[end_idx[b - 1]] - ts[start_idx[a]]) for a, b in segment_bounds(win_seg))
    attack_s = sum(float(ts[e1] - ts[e0]) for e0, e1 in episodes)
    benign_h = (covered - attack_s) / 3600.0
    return {
        "model": model_name, "scenario": scen, "k": k, "threshold": thr,
        "windows": int(len(raw)), "attack_windows": int(y_true.sum()),
        "precision": m["precision"], "recall": m["recall"], "f1": m["f1_score"],
        "fpr": m["false_positive_rate"], "fp_windows": int(m["false_positives"]),
        "f1_raw": m_raw["f1_score"], "recall_raw": m_raw["recall"], "fpr_raw": m_raw["false_positive_rate"],
        "episodes": len(episodes), "detected": detected,
        "delay_frames_median": float(np.median(delays_f)) if delays_f else None,
        "delay_ms_median": float(np.median(delays_ms)) if delays_ms else None,
        "delay_ms_max": float(np.max(delays_ms)) if delays_ms else None,
        "false_alarms": fa, "benign_hours": benign_h, "false_alarms_per_h": fa / benign_h if benign_h > 0 else None,
        "raw_alarm_share_benign": float(raw[y_true == 0].mean()) if (y_true == 0).any() else None,
    }


def main():
    HCRL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    thr = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_features = np.load(HCRL_FEATURES_DIR / "normal_train.npy", mmap_mode="r").shape[1]
    ae = AELSTM(num_features=num_features, hidden_size=HIDDEN_SIZE, latent_dim=LATENT_DIM, sequence_length=SEQ_LEN).to(device)
    ae.load_state_dict(torch.load(AE_WEIGHTS, map_location=device))
    ae.eval()
    iforest = CANIsolationForest.load(IF_MODEL)

    rows = []
    for scen in ["normal_test", "other_benign"] + list(ATTACK_FILES):
        x, labels, ts, segments = load_scenario(scen)
        logger.info(f"{scen}: {len(x):,} frames")
        start_idx, ae_sc, if_sc = score_scenario(scen, x, segments, ae, iforest, device)
        for model_name, sc in [("ae_lstm", ae_sc), ("iforest", if_sc)]:
            for k in [1, PERSISTENCE_K]:
                r = evaluate(scen, model_name, sc, thr[model_name]["threshold"], start_idx, labels, ts, segments, k)
                rows.append(r)
                if k == PERSISTENCE_K:
                    logger.success(f"{model_name:8} {scen:12} F1={r['f1']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
                                   f"FPR={r['fpr']:.5f} ep={r['detected']}/{r['episodes']} delay={r['delay_ms_median']} ms "
                                   f"FA={r['false_alarms']} ({r['false_alarms_per_h']:.1f}/h)")

    (HCRL_REPORTS_DIR / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with open(HCRL_REPORTS_DIR / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    logger.success(f"Saved {HCRL_REPORTS_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
