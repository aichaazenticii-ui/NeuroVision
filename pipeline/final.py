"""Final model (row 7): logistic regression on recording context + movement features.

Trains on the 80 TRAINING children, evaluates on the 80 TEST children ONCE, then writes
per-child SHAP explanations as JSON for the LLM report stage.

Run next to motion.py, after `motion.py extract`:   python final.py

Safety: if final_test_metrics.json already exists the script refuses to run, so the test
set cannot be used twice by accident. Delete that file only if you accept that any
number it produces is no longer a clean test result.
"""
import argparse
import csv
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from motion import child_table

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="work")
a = ap.parse_args()
out = Path(a.out)
lock = out / "final_test_metrics.json"
if lock.exists():
    raise SystemExit(f"STOP: {lock} exists. The test set was already used once.")

REC = ["people", "empty", "fps"]
REC_NAMES = ["average number of people in the scene",
             "share of frames with nobody detected",
             "video frame rate (fps)"]
PART = {"neck_shoulders": "neck and shoulders", "arm_orange": "arm (orange segment)",
        "arm_green": "arm (green segment)", "side_teal": "torso side / leg (teal)",
        "side_blue": "torso side / leg (blue)", "head": "head"}
AGG = {"mean_over_clips": "average across clips",
       "spread_over_clips": "how much it differs between clips",
       "p90_over_clips": "90th percentile across clips"}
LIMITATIONS = [
    "Screening-research output on skeleton videos from ADOS sessions; NOT a diagnosis.",
    "Cross-validated performance is modest (see model_info); individual outputs are uncertain.",
    "Measures describe the whole scene (child, examiner, caregivers), not the child alone.",
    "Recording context (number of people in the scene) carries signal that is not child movement.",
    "Features come from colour-based skeleton parts, a coarse measurement.",
]


def readable(name):
    ch, kind, agg = name.split("|")
    what = "level (average over time)" if kind == "level" else "variability over time"
    if ch.startswith("motion_"):
        s = f"movement of {PART[ch[7:]]}, {what}"
    elif ch.startswith("visible_"):
        s = f"visibility of {PART[ch[8:]]}, {what}"
    elif ch == "body_speed":
        s = f"body speed (body heights per second), {what}"
    elif ch == "posture_height_width":
        s = f"posture (height/width ratio), {what}"
    else:
        s = f"distance between the two closest people, {what}"
    return f"{s}; {AGG[agg]}"


def group_of(name):
    if name in REC_NAMES:
        return "recording context"
    ch = name.split("|")[0] if "|" in name else name
    if ch.startswith("motion_"):
        return "movement"
    if ch.startswith("visible_"):
        return "body-part visibility"
    return {"body_speed": "body speed", "posture_height_width": "posture"}.get(
        ch, "distance between people")


def load(split):
    ids, X, y, names = child_table(out, split)
    kids = defaultdict(list)
    with open(out / "clips.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                kids[r["child"]].append(r)
    Q = np.array([[np.mean([float(r[k]) for r in kids[c]]) for k in REC] for c in ids])
    return ids, np.column_stack([Q, X]), y, names


def fit_prep(M):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fill = np.nan_to_num(np.nanmean(M, axis=0))
    A = np.where(np.isnan(M), fill, M)
    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd[sd < 1e-8] = 1
    return fill, mu, sd


def transform(M, prep):
    fill, mu, sd = prep
    return (np.where(np.isnan(M), fill, M) - mu) / sd


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def metrics(y, p):
    h = (p > 0.5).astype(int)
    tp, tn = int(((h == 1) & (y == 1)).sum()), int(((h == 0) & (y == 0)).sum())
    fp, fn = int(((h == 1) & (y == 0)).sum()), int(((h == 0) & (y == 1)).sum())
    lo, hi = wilson(tp + tn, len(y))
    return {"n": len(y), "correct": tp + tn, "accuracy": (tp + tn) / len(y),
            "accuracy_ci95": [lo, hi], "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "auc": float(roc_auc_score(y, p)),
            "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}}


def new_model():
    return LogisticRegression(C=0.1, max_iter=5000)      # same setting as the CV analysis


# ------------------------------------------------------------ training side only
ids_tr, X_tr, y_tr, names = load("train")
print(f"train children {len(ids_tr)}   features {X_tr.shape[1]}   per class {np.bincount(y_tr).tolist()}")

cv_auc, cv_acc = [], []                                  # same procedure as sensitivity.py row 7
for seed in range(10):
    p = np.zeros(len(y_tr))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X_tr, y_tr):
        prep = fit_prep(X_tr[tr])
        m = new_model().fit(transform(X_tr[tr], prep), y_tr[tr])
        p[va] = m.predict_proba(transform(X_tr[va], prep))[:, 1]
    cv_auc.append(roc_auc_score(y_tr, p))
    cv_acc.append(((p > 0.5) == y_tr).mean())
print(f"5-fold CV on training children (10 repeats): AUC {np.mean(cv_auc):.3f}   "
      f"accuracy {np.mean(cv_acc):.3f}   [sensitivity.py row 7 reported AUC 0.651]")

prep = fit_prep(X_tr)
Z_tr = transform(X_tr, prep)
model = new_model().fit(Z_tr, y_tr)
ref_prep = fit_prep(X_tr[:, :3])                         # reference: recording context only
ref_model = new_model().fit(transform(X_tr[:, :3], ref_prep), y_tr)

# ------------------------------------------------------------ the single test evaluation
ids_te, X_te, y_te, _ = load("test")
Z_te = transform(X_te, prep)
p_te = model.predict_proba(Z_te)[:, 1]
p_ref = ref_model.predict_proba(transform(X_te[:, :3], ref_prep))[:, 1]
res = {"model": "logistic regression C=0.1 on recording context (3) + movement features (90)",
       "test": metrics(y_te, p_te),
       "reference_recording_only_not_selected": metrics(y_te, p_ref),
       "cv_on_train": {"auc_mean": float(np.mean(cv_auc)), "accuracy_mean": float(np.mean(cv_acc))}}
lock.write_text(json.dumps(res, indent=2))               # written first: the test is now spent

# ------------------------------------------------------------ SHAP (exact for a linear model)
# With standardised inputs and the training mean as background, the SHAP value of feature j
# is coef_j * z_j, and base value + sum of SHAP values = the model's log-odds.
coef, base = model.coef_[0], float(model.intercept_[0])
shap = Z_te * coef
logit = base + shap.sum(axis=1)
assert np.allclose(logit, model.decision_function(Z_te), atol=1e-8), "SHAP does not add up"
A_tr = np.where(np.isnan(X_tr), prep[0], X_tr)
rep = out / "reports"
rep.mkdir(exist_ok=True)
names_all = REC_NAMES + [readable(n) for n in names]
groups = np.array([group_of(n) for n in REC_NAMES] + [group_of(n) for n in names])
cards = []
for i, cid in enumerate(ids_te):
    order = np.argsort(-np.abs(shap[i]))[:5]
    by_group = {g: float(shap[i][groups == g].sum()) for g in dict.fromkeys(groups)}
    total_abs = float(np.abs(shap[i]).sum()) or 1.0
    p = float(p_te[i])
    card = {
        "child_id": cid.split("/")[-1],
        "prediction": "ASD-like pattern" if p > 0.5 else "TD-like pattern",
        "probability_asd": round(p, 3),
        "certainty_note": ("close to the decision boundary" if abs(p - 0.5) < 0.1
                           else "moderately far from the decision boundary"),
        "top_features": [{
            "feature": names_all[j],
            "value": None if np.isnan(X_te[i, j]) else round(float(X_te[i, j]), 4),
            "missing_replaced_by_training_average": bool(np.isnan(X_te[i, j])),
            "percentile_among_training_children": round(float((A_tr[:, j] < (prep[0][j] if np.isnan(X_te[i, j]) else X_te[i, j])).mean() * 100)),
            "effect": "toward ASD-like" if shap[i, j] > 0 else "toward TD-like",
            "contribution_log_odds": round(float(shap[i, j]), 3)} for j in order],
        "contribution_by_group_log_odds": {g: round(v, 3) for g, v in by_group.items()},
        "share_of_explanation_from_recording_context":
            round(float(np.abs(shap[i][groups == "recording context"]).sum()) / total_abs, 3),
        "model_info": {"cv_auc_training_children": round(float(np.mean(cv_auc)), 3),
                       "test_accuracy": round(res["test"]["accuracy"], 3),
                       "test_auc": round(res["test"]["auc"], 3), "children_in_test": len(y_te)},
        "limitations": LIMITATIONS,
    }
    (rep / f"{card['child_id']}.json").write_text(json.dumps(card, indent=2))
    cards.append(card)
with open(out / "predictions_test.csv", "w", newline="") as f:     # labels kept OUT of the JSON
    w = csv.writer(f)
    w.writerow(["child_id", "true_label", "p_asd", "p_asd_recording_only"])
    w.writerows([c["child_id"], int(y), round(float(p), 4), round(float(q), 4)]
                for c, y, p, q in zip(cards, y_te, p_te, p_ref))
with open(out / "global_importance.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["feature", "group", "mean_abs_shap_test", "coefficient"])
    imp = np.abs(shap).mean(axis=0)
    w.writerows([[names_all[j], groups[j], round(float(imp[j]), 4), round(float(coef[j]), 4)]
                 for j in np.argsort(-imp)])

t, r = res["test"], res["reference_recording_only_not_selected"]
print(f"\nTEST (80 children, used once): {t['correct']}/{t['n']} correct   "
      f"accuracy {t['accuracy']:.4f}  95% CI {t['accuracy_ci95'][0]:.3f}-{t['accuracy_ci95'][1]:.3f}")
print(f"  sensitivity {t['sensitivity']:.3f}  specificity {t['specificity']:.3f}  AUC {t['auc']:.3f}  "
      f"confusion {t['confusion']}")
print(f"reference, recording context only (NOT selected): accuracy {r['accuracy']:.4f}  AUC {r['auc']:.3f}")
print(f"wrote {len(cards)} JSON files to {rep}, plus predictions_test.csv and global_importance.csv")
