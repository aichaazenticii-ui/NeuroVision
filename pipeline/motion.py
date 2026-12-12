#!/usr/bin/env python3
"""NeuroVision, stage 1: interpretable movement features from rendered OpenPose videos.

    python motion.py extract --data <dataset folder> --out work
    python motion.py cv      --out work            (training children only)
    python motion.py preview --video clip.mp4 --png preview.png
"""
import argparse
import csv
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HZ = 5          # samples per second; clips mix 25 and 30 fps, so sample by time
STEPS = 24      # 4.8 s, the shortest duration seen
# Hue ranges in OpenCV units (0-179). Check them with `preview`.
GROUPS = {
    "neck_shoulders": [(0, 9), (173, 179)],
    "arm_orange":     [(10, 32)],
    "arm_green":      [(33, 54)],
    "side_teal":      [(55, 87)],     # torso side and leg
    "side_blue":      [(88, 124)],    # torso side and leg
    "head":           [(125, 172)],
}
CHANNELS = ([f"motion_{g}" for g in GROUPS] + [f"visible_{g}" for g in GROUPS]
            + ["body_speed", "posture_height_width", "people_distance"])


def group_masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    colored = (hsv[..., 1] > 110) & (hsv[..., 2] > 60)
    out = []
    for ranges in GROUPS.values():
        m = np.zeros(h.shape, bool)
        for lo, hi in ranges:
            m |= (h >= lo) & (h <= hi)
        out.append(m & colored)
    return np.stack(out)


def find_people(union):
    """Rough person blobs: (x, y, height, width). Overlapping people merge."""
    blob = cv2.dilate(union.astype(np.uint8), np.ones((5, 5), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(blob)
    return [(cent[i][0], cent[i][1], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_WIDTH])
            for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= 120 and stats[i, cv2.CC_STAT_HEIGHT] >= 20]


def sample_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        return [], 0.0
    wanted = [int(round(k / HZ * fps)) for k in range(STEPS)]
    frames, i = [], 0
    while len(frames) < STEPS:
        ok, img = cap.read()
        if not ok:
            break
        if i == wanted[len(frames)]:
            frames.append(img)
        i += 1
    cap.release()
    return frames, fps


def clip_features(path):
    """(series[STEPS, channels] with NaN where unmeasurable, fps, n_samples, empty, people)."""
    frames, fps = sample_frames(path)
    x = np.full((STEPS, len(CHANNELS)), np.nan, np.float32)
    g = len(GROUPS)
    prev_m, prev_p, counts, empty = None, [], [], 0
    kernel = np.ones((3, 3), np.uint8)
    for t, img in enumerate(frames):
        raw = group_masks(img)
        m = np.stack([cv2.dilate(r.astype(np.uint8), kernel) for r in raw]).astype(bool)
        people = find_people(raw.any(axis=0))
        counts.append(len(people))
        empty += not people
        x[t, g:2 * g] = raw.reshape(g, -1).sum(axis=1) >= 8
        if prev_m is not None:
            for j in range(g):
                union = (m[j] | prev_m[j]).sum()
                if union >= 20:                       # share of pixels that changed
                    x[t, j] = (m[j] ^ prev_m[j]).sum() / union
            speeds = []
            for px, py, ph, _ in people:
                if prev_p:
                    q = min(prev_p, key=lambda q: np.hypot(px - q[0], py - q[1]))
                    d = np.hypot(px - q[0], py - q[1])
                    if d < img.shape[1] * 0.15:       # same person
                        speeds.append(d / max(ph, q[2]) * HZ)  # body heights per second
            if speeds:
                x[t, 2 * g] = np.mean(speeds)
        if people:
            x[t, 2 * g + 1] = np.mean([h / w for _, _, h, w in people])
        if len(people) >= 2:
            d = [np.hypot(a[0] - b[0], a[1] - b[1]) / ((a[2] + b[2]) / 2)
                 for i, a in enumerate(people) for b in people[i + 1:]]
            x[t, 2 * g + 2] = min(d)
        prev_m, prev_p = m, people
    return (x, fps, len(frames), empty / max(len(frames), 1),
            float(np.mean(counts)) if counts else 0.0)


def index_videos(root):
    rows = []
    for p in sorted(Path(root).rglob("*.mp4")):
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            continue
        parts = [s.lower() for s in p.parts]
        split = {"training_set": "train", "testing_set": "test"}.get(parts[-3])
        label = {"asd": 1, "td": 0}.get(parts[-2])
        m = re.match(r"(.+?)_part_(\d+)$", p.stem)
        if split is None or label is None or not m:
            raise SystemExit(f"Unexpected path: {p}")
        rows.append({"path": str(p), "split": split, "label": label,
                     "child": f"{split}/{parts[-2]}/{m.group(1)}", "part": int(m.group(2))})
    return rows


def _one(path):
    cv2.setNumThreads(1)
    return clip_features(path)


def cmd_extract(a):
    rows = index_videos(a.data)
    if not rows:
        raise SystemExit("No .mp4 files found")
    series = np.zeros((len(rows), STEPS, len(CHANNELS)), np.float32)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (x, fps, n, empty, people) in enumerate(
                ex.map(_one, [r["path"] for r in rows], chunksize=16)):
            series[i] = x
            rows[i].update(fps=round(fps, 2), samples=n, empty=round(empty, 3),
                           people=round(people, 2))
            if (i + 1) % 200 == 0 or i + 1 == len(rows):
                print(f"\r{i + 1}/{len(rows)}", end="", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "motion.npz", series=series, channels=np.array(CHANNELS))
    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Quality control, training set only. These columns are NOT model features.
    print("\nQC (training set): recording differences between classes would be shortcuts")
    for lab, name in ((0, "TD "), (1, "ASD")):
        s = [r for r in rows if r["split"] == "train" and r["label"] == lab]
        if s:
            print(f"  {name} clips={len(s)} fps={dict(Counter(round(r['fps']) for r in s))} "
                  f"empty={np.mean([r['empty'] for r in s]):.3f} "
                  f"people={np.mean([r['people'] for r in s]):.2f} "
                  f"short={sum(r['samples'] < STEPS for r in s)}")


def child_table(out, split="train"):
    """One named feature vector per child of one split."""
    series = np.load(Path(out) / "motion.npz")["series"]
    with open(Path(out) / "clips.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    kids = defaultdict(list)
    for i, r in enumerate(rows):
        if r["split"] == split:
            kids[r["child"]].append(i)
    ids = sorted(kids)
    X, y = [], []
    for c in ids:
        s = series[kids[c]]                                   # clips x steps x channels
        ok = ~np.isnan(s)
        n = ok.sum(axis=1)
        mean = np.where(ok, s, 0).sum(axis=1) / np.maximum(n, 1)
        dev = np.where(ok, s - mean[:, None, :], 0)
        std = np.sqrt((dev ** 2).sum(axis=1) / np.maximum(n, 1))
        mean[n == 0] = np.nan
        std[n < 2] = np.nan
        feats = []
        for j in range(len(CHANNELS)):
            for v in (mean[:, j], std[:, j]):
                v = v[~np.isnan(v)]
                feats += ([v.mean(), v.std(), np.percentile(v, 90)] if v.size
                          else [np.nan] * 3)
        X.append(feats)
        y.append(int(rows[kids[c][0]]["label"]))
    names = [f"{ch}|{w}|{agg}" for ch in CHANNELS for w in ("level", "variability")
             for agg in ("mean_over_clips", "spread_over_clips", "p90_over_clips")]
    return ids, np.array(X), np.array(y), names


def cmd_cv(a):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ids, X, y, names = child_table(a.out)
    print(f"children {len(ids)}  features {X.shape[1]}  per class {np.bincount(y).tolist()}")
    with open(Path(a.out) / "child_features_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["child", "label"] + names)
        w.writerows([c, l] + list(v) for c, l, v in zip(ids, y, X))
    models = {
        "logistic regression": lambda: make_pipeline(
            SimpleImputer(keep_empty_features=True), StandardScaler(),
            LogisticRegression(C=0.1, max_iter=5000)),
        "random forest": lambda: make_pipeline(
            SimpleImputer(keep_empty_features=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0)),
    }

    def run(make, labels, seed):
        p = np.zeros(len(labels))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, labels):
            p[va] = make().fit(X[tr], labels[tr]).predict_proba(X[va])[:, 1]
        return ((p > 0.5) == labels).mean(), roc_auc_score(labels, p)

    for name, make in models.items():
        res = np.array([run(make, y, s) for s in range(10)])
        print(f"{name:20s} accuracy {res[:, 0].mean():.4f} +/- {res[:, 0].std(ddof=1):.4f}  "
              f"AUC {res[:, 1].mean():.4f}")
    # Could shuffled labels do as well? Uses logistic regression (fast).
    make = models["logistic regression"]
    real = np.mean([run(make, y, s)[1] for s in range(10)])
    rng = np.random.default_rng(0)
    null = []
    for _ in range(a.permutations):
        z = rng.permutation(y)
        null.append(np.mean([run(make, z, s)[1] for s in range(10)]))
    p = (1 + sum(v >= real for v in null)) / (1 + len(null))
    print(f"permutation test (logistic, AUC): real {real:.3f}, shuffled 95th percentile "
          f"{np.percentile(null, 95):.3f}, p = {p:.3f}")


def cmd_preview(a):
    frames, _ = sample_frames(a.video)
    img = frames[len(frames) // 2]
    tiles = [img.copy()]
    for name, m in zip(GROUPS, group_masks(img)):
        t = np.zeros_like(img)
        t[m] = img[m]
        tiles.append(t)
    tiles.append(np.zeros_like(img))
    for t, name in zip(tiles, ["original"] + list(GROUPS)):
        cv2.putText(t, name, (5, 14), 0, 0.45, (255, 255, 255), 1)
        t[-1, :] = t[:, -1] = 255
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(a.png, cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print("wrote", a.png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("extract")
    s.add_argument("--data", required=True)
    s.add_argument("--out", default="work")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    s = sub.add_parser("cv")
    s.add_argument("--out", default="work")
    s.add_argument("--permutations", type=int, default=100)
    s = sub.add_parser("preview")
    s.add_argument("--video", required=True)
    s.add_argument("--png", default="preview.png")
    a = ap.parse_args()
    {"extract": cmd_extract, "cv": cmd_cv, "preview": cmd_preview}[a.cmd](a)
