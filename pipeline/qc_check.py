"""Shortcut check: can recording properties ALONE separate ASD from TD?
Training children only. Run after `motion.py extract`:   python qc_check.py
"""
import csv
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

kids = defaultdict(list)
with open("work/clips.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["split"] == "train":
            kids[r["child"]].append(r)
ids = sorted(kids)
y = np.array([int(kids[c][0]["label"]) for c in ids])
cols = {k: np.array([np.mean([float(r[k]) for r in kids[c]]) for c in ids])
        for k in ("fps", "empty", "people")}
print("children", len(ids), "per class", np.bincount(y).tolist())

sets = {"fps only": ["fps"], "empty only": ["empty"], "people only": ["people"],
        "all three": ["fps", "empty", "people"]}
for name, keys in sets.items():
    X = np.column_stack([cols[k] for k in keys])
    acc, auc = [], []
    for seed in range(10):
        p = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            p[va] = model.fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        acc.append(((p > 0.5) == y).mean())
        auc.append(roc_auc_score(y, p))
    print(f"{name:12s} accuracy {np.mean(acc):.4f}  AUC {np.mean(auc):.4f}")
for k, v in cols.items():
    print(f"mean {k:7s} TD {v[y == 0].mean():.3f}   ASD {v[y == 1].mean():.3f}")
