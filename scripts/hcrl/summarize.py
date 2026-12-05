"""
Step 4 of the HCRL check: the summary used in the thesis, for all training variants.

Works only on the scores cached by evaluate.py, so nothing is trained or scored again. Besides the
results of each model it reports the two models combined with OR, to see whether they complement each
other. The share of alarm windows among attack-free windows is split into windows less than 1 s after
the last injected frame and later ones. The former can still carry traces of the attack, e.g. in
delta_t, while the latter show how the models judge traffic that the attack no longer affects.

Run from the project root:  uv run python -m scripts.hcrl.summarize
"""
import json

import numpy as np

from config import DATA_DIR, REPORTS_DIR
from scripts.hcrl.common import ATTACK_FILES, PERSISTENCE_K, SEQ_LEN, segment_bounds
from src.utils.metrics import align_window_labels, apply_persistence_filter, calculate_metrics


def filtered(raw, win_seg, k):
    out = np.zeros_like(raw)
    for a, b in segment_bounds(win_seg):
        out[a:b] = apply_persistence_filter(raw[a:b], k)
    return out


rows = []
for variant in ["normal_run", "session", "normal_run_e2400"]:
    fdir = DATA_DIR / "processed" / "hcrl" / variant
    thr = json.loads((REPORTS_DIR / "hcrl" / variant / "thresholds.json").read_text(encoding="utf-8"))
    for scen in ["normal_test", "other_benign"] + list(ATTACK_FILES):
        d = np.load(fdir / f"scores_{scen}.npz")
        s = d["start_idx"]
        e = s + SEQ_LEN - 1
        if scen in ("normal_test", "other_benign"):
            labels = np.zeros(e[-1] + 1, np.int8)
            seg = np.zeros(e[-1] + 1, np.int32)
            ts = np.load(fdir / f"{scen}_timestamps.npy")
        else:
            labels = np.load(fdir / f"{scen}_labels.npy")
            seg = np.load(fdir / f"{scen}_segments.npy")
            ts = np.load(fdir / f"{scen}_timestamps.npy")
        y = (align_window_labels(labels, SEQ_LEN, 1)[s] > 0).astype(np.int8)
        al = {m: filtered((d[m if m == "iforest" else "ae"] > thr[m]["threshold"]).astype(np.int8), seg[s], PERSISTENCE_K)
              for m in ["ae_lstm", "iforest"]}
        al["or"] = (al["ae_lstm"] | al["iforest"]).astype(np.int8)
        att = np.flatnonzero(labels)
        if att.size:
            pos = np.searchsorted(att, s) - 1
            t_since = np.where(pos >= 0, ts[s] - ts[att[np.maximum(pos, 0)]], np.inf)
        else:
            t_since = np.full(len(s), np.inf)
        benign = y == 0
        r = {"variant": variant, "scenario": scen, "windows": int(len(s)), "attack_windows": int(y.sum())}
        for m, a in al.items():
            mm = calculate_metrics(y, a)
            r.update({f"{m}_precision": mm["precision"], f"{m}_recall": mm["recall"], f"{m}_f1": mm["f1_score"],
                      f"{m}_fpr": mm["false_positive_rate"],
                      f"{m}_fpr_near": float(a[benign & (t_since < 1.0)].mean()) if (benign & (t_since < 1.0)).any() else None,
                      f"{m}_fpr_far": float(a[benign & (t_since >= 1.0)].mean())})
        rows.append(r)
        print(f"{variant:10} {scen:12} " + " | ".join(
            f"{m}: P={r[m + '_precision']:.3f} R={r[m + '_recall']:.3f} F1={r[m + '_f1']:.3f} FPR={r[m + '_fpr']:.4f} "
            f"(<1s {r[m + '_fpr_near'] if r[m + '_fpr_near'] is None else round(r[m + '_fpr_near'], 4)}, >=1s {r[m + '_fpr_far']:.4f})"
            for m in al))

(REPORTS_DIR / "hcrl" / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
