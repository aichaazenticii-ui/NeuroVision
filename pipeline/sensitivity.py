"""Does movement carry information beyond recording conditions? Training children only.
Run after `motion.py extract`, next to motion.py:   python sensitivity.py
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from motion import child_table

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="work")
ap.add_argument("--permutations", type=int, default=200)
a = ap.parse_args()

ids, X, y, names = child_table(a.out)
kids = defaultdict(list)
with open(f"{a.out}/clips.csv", newline="") as f:
    for r in csv.DictReader(f):
        kids[r["child"]].append(r)
Q = np.array([[np.mean([float(r[k]) for r in kids[c]]) for k in ("people", "empty", "fps")]
              for c in ids])


def columns(keep):
    return [i for i, n in enumerate(names) if keep(n.split("|")[0])]


every = columns(lambda c: True)
no_direct = columns(lambda c: c != "people_distance" and not c.startswith("visible_"))
motion_only = columns(lambda c: c.startswith("motion_"))


def cv_auc(M, labels, seed, adjust):
    """5-fold AUC. All preprocessing is fitted on the training folds only."""
    p = np.zeros(len(labels))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(M, labels):
        mean = np.nan_to_num(np.nanmean(M[tr], axis=0))
        A = np.where(np.isnan(M[tr]), mean, M[tr])
        B = np.where(np.isnan(M[va]), mean, M[va])
        if adjust:                       # remove what people/empty/fps can explain
            Za = np.column_stack([np.ones(len(tr)), Q[tr]])
            Zb = np.column_stack([np.ones(len(va)), Q[va]])
            coef = np.linalg.lstsq(Za, A, rcond=None)[0]
            A, B = A - Za @ coef, B - Zb @ coef
        mu, sd = A.mean(axis=0), A.std(axis=0)
        sd[sd < 1e-8] = 1
        model = LogisticRegression(C=0.1, max_iter=5000).fit((A - mu) / sd, labels[tr])
        p[va] = model.predict_proba((B - mu) / sd)[:, 1]
    return roc_auc_score(labels, p)


variants = [
    ("1 all movement features", X[:, every], False),
    ("2 without visible_* and people_distance", X[:, no_direct], False),
    ("3 motion_* only", X[:, motion_only], False),
    ("4 all, adjusted for recording", X[:, every], True),
    ("5 motion_* only, adjusted", X[:, motion_only], True),
    ("6 recording only (people, empty, fps)", Q, False),
    ("7 recording + all movement", np.column_stack([Q, X[:, every]]), False),
]
rng = np.random.default_rng(0)
shuffles = [rng.permutation(len(y)) for _ in range(a.permutations)]
print(f"children {len(y)}   {'variant':40s} features   AUC     shuffled95   p")
for name, M, adjust in variants:
    real = np.mean([cv_auc(M, y, s, adjust) for s in range(10)])
    # Shuffle labels; one fold seed per shuffle would be noisier than the real value,
    # so each shuffle is averaged over the same 10 seeds.
    null = [np.mean([cv_auc(M, y[o], s, adjust) for s in range(10)]) for o in shuffles]
    p = (1 + sum(v >= real for v in null)) / (1 + len(null))
    print(f"{name:52s} {M.shape[1]:5d}   {real:.3f}   {np.percentile(null, 95):.3f}       {p:.3f}",
          flush=True)
