#!/usr/bin/env python3
"""Replication kit for the video branch of Natraj et al. 2024 (PLOS ONE, e0308388)
on the public OpenPose-ADOS subsample (Zenodo 22641170).

Commands: inspect -> features -> train -> eval -> compare
TensorFlow/Keras is imported only by `features` and `train`.
"""
import argparse
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SPLITS = {"train": "train", "training": "train", "test": "test", "testing": "test"}
ASD_TOKENS = {"asd", "autism", "autistic", "tsa"}
TD_TOKENS = {"td", "tc", "typical", "control", "controls", "non", "nonasd"}
MAX_FRAMES = 6          # clips are about 5 s and one frame per second is sampled
FEAT_DIM = 7 * 7 * 512  # VGG16 include_top=False at 224x224


# ---------------------------------------------------------------- inspect
def _tokens(name):
    return set(re.split(r"[^a-z0-9]+", name.lower())) - {""}


def parse_path(rel, child_regex=None):
    """Return (split, label, child_id); label 1 = ASD. None where not detected."""
    split = label = None
    for part in reversed(rel.parts[:-1]):          # deepest folder first
        t = _tokens(part)
        if split is None:
            split = next((SPLITS[x] for x in t if x in SPLITS), None)
        if label is None and not t & {"data", "anonymized"}:
            if t & TD_TOKENS:
                label = 0
            elif t & ASD_TOKENS:
                label = 1
    if child_regex:
        m = re.search(child_regex, rel.as_posix())
        child = m.group(1) if m else None
    else:
        parent = rel.parts[-2] if len(rel.parts) > 1 else ""
        t = _tokens(parent)
        if parent and not t & (set(SPLITS) | ASD_TOKENS | TD_TOKENS):
            child = parent                          # one folder per child
        else:                                       # <child>_<clip number>.mp4
            child = re.sub(r"[ _\-.]*\(?\d+\)?$", "", rel.stem) or None
    return split, label, child


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_inspect(a):
    root = Path(a.data)
    files = sorted(p for p in root.rglob("*")
                   if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("._")
                   and "__MACOSX" not in p.parts)
    if not files:
        raise SystemExit(f"No video files under {root}")
    rows, bad = [], []
    for p in files:
        split, label, child = parse_path(p.relative_to(root), a.child_regex)
        if split is None or label is None or child is None:
            bad.append(p.relative_to(root).as_posix())
            continue
        rows.append({"path": str(p.resolve()), "split": split, "label": label,
                     "child": f"{split}/{label}/{child}", "raw_child": child})
    print(f"videos found: {len(files)}   parsed: {len(rows)}   unparsed: {len(bad)}")
    print("sample paths:")
    for p in files[:3] + files[-3:]:
        print("  ", p.relative_to(root).as_posix())
    children = {r["child"]: (r["split"], r["label"]) for r in rows}
    per_group = Counter(children.values())
    clips = Counter(r["child"] for r in rows)
    print("children per (split, label):", dict(sorted(per_group.items())))
    if clips:
        print("clips per child: min", min(clips.values()), "max", max(clips.values()))
    ids = defaultdict(set)
    for r in rows:
        ids[r["raw_child"]].add((r["split"], r["label"]))
    reused = [k for k, v in ids.items() if len(v) > 1]
    if reused:
        print(f"NOTE: {len(reused)} child names occur in more than one group, e.g. {reused[:5]}."
              " Check by eye whether these are the same child (leakage) or just reused numbering.")
    expected = {(s, l): 40 for s in ("train", "test") for l in (0, 1)}
    if bad or dict(per_group) != expected:
        if bad:
            print("unparsed examples:", bad[:5])
        msg = "Layout does not match 40 children per (split, label). Fix with --child-regex."
        if not a.force:
            raise SystemExit("STOP: " + msg)
        print("WARNING:", msg)
    write_csv(Path(a.out) / "manifest.csv", rows)
    print("wrote", Path(a.out) / "manifest.csv")


# ---------------------------------------------------------------- features
def read_frames(path, max_frames=MAX_FRAMES):
    """One frame per second, same seek-then-read logic as the authors' extractor."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    cap.read()
    frames = []
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, len(frames) * 1000)
        ok, img = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA))
    cap.release()
    return frames


def cmd_features(a):
    from keras.applications.vgg16 import VGG16, preprocess_input
    out = Path(a.out)
    rows = read_csv(out / "manifest.csv")
    n = len(rows)
    feat_path, len_path = out / "features.npy", out / "lengths.npy"
    if feat_path.exists() and len_path.exists():
        feats = np.lib.format.open_memmap(feat_path, mode="r+")
        lengths = np.lib.format.open_memmap(len_path, mode="r+")
        assert feats.shape[0] == n, "manifest changed: delete features.npy and lengths.npy"
    else:
        feats = np.lib.format.open_memmap(feat_path, "w+", np.float16, (n, MAX_FRAMES, FEAT_DIM))
        lengths = np.lib.format.open_memmap(len_path, "w+", np.int16, (n,))
        lengths[:] = -1                              # -1 = not done yet
    vgg = VGG16(include_top=False, weights="imagenet")
    vgg.compile(jit_compile=False)

    pending, buf = [], []

    def flush():
        if not pending:
            return
        # BGR frames go straight into preprocess_input, exactly as in the original code.
        x = preprocess_input(np.asarray(buf, dtype=np.float32))
        y = np.asarray(vgg.predict_on_batch(x)).reshape(len(buf), -1)
        start = 0
        for i, k in pending:
            feats[i, :k] = y[start:start + k]
            start += k
        feats.flush()                                # data first, then mark as done
        for i, k in pending:
            lengths[i] = k
        lengths.flush()
        pending.clear()
        buf.clear()

    for i, r in enumerate(rows):
        if lengths[i] >= 0:
            continue
        frames = read_frames(r["path"])
        if not frames:
            raise SystemExit(f"Could not decode any frame: {r['path']}")
        pending.append((i, len(frames)))
        buf.extend(frames)
        if len(buf) >= a.batch:
            flush()
            print(f"\r{i + 1}/{n}", end="", flush=True)
    flush()
    print("\nframes per clip:", dict(sorted(Counter(lengths.tolist()).items())))


# ---------------------------------------------------------------- splits
def child_folds(rows, k, seed):
    """Stratified child-level folds over TRAIN children only."""
    rng = random.Random(seed)
    fold = {}
    for label in ("0", "1"):
        ids = sorted({r["child"] for r in rows if r["split"] == "train" and r["label"] == label})
        rng.shuffle(ids)
        for j, c in enumerate(ids):
            fold[c] = j % k
    return fold


def make_split(rows, val_mode, seed, fold=None, k=5):
    """Return index arrays (fit, val, predict)."""
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    if fold is None:
        predict = [i for i, r in enumerate(rows) if r["split"] == "test"]
        pool = train
    else:                                            # development: test set never touched
        f = child_folds(rows, k, seed=0)             # folds stay fixed across model seeds
        predict = [i for i in train if f[rows[i]["child"]] == fold]
        pool = [i for i in train if f[rows[i]["child"]] != fold]
    rng = random.Random(seed)
    if val_mode == "clip":      # as in the authors' code: one child can be on both sides
        shuffled = pool[:]
        rng.shuffle(shuffled)
        n_val = math.ceil(0.2 * len(shuffled))
        val, fit = shuffled[:n_val], shuffled[n_val:]
    else:                       # 20% of children, stratified
        held = set()
        for label in ("0", "1"):
            ids = sorted({rows[i]["child"] for i in pool if rows[i]["label"] == label})
            rng.shuffle(ids)
            held |= set(ids[:max(1, round(0.2 * len(ids)))])
        val = [i for i in pool if rows[i]["child"] in held]
        fit = [i for i in pool if rows[i]["child"] not in held]
        rng.shuffle(fit)
    return np.array(fit), np.array(val), np.array(predict)


# ---------------------------------------------------------------- train
def cmd_train(a):
    import keras
    from keras import layers
    out = Path(a.out)
    rows = read_csv(out / "manifest.csv")
    feats = np.load(out / "features.npy", mmap_mode="r")
    lengths = np.load(out / "lengths.npy")
    assert (lengths > 0).all(), "feature extraction is incomplete"
    keras.utils.set_random_seed(a.seed)
    fit, val, pred = make_split(rows, a.val, a.seed, a.fold)
    T = int(np.mean([lengths[i] for i, r in enumerate(rows) if r["split"] == "train"]))
    y = np.eye(2, dtype=np.float32)[[int(r["label"]) for r in rows]]
    print(f"frames per clip used: {T} | fit {len(fit)} val {len(val)} predict {len(pred)}")

    class Batches(keras.utils.PyDataset):
        def __init__(self, idx, drop_last=True):
            super().__init__()
            self.idx = idx
            self.n = len(idx) // a.batch if drop_last else math.ceil(len(idx) / a.batch)

        def __len__(self):
            return self.n

        def __getitem__(self, b):
            ids = self.idx[b * a.batch:(b + 1) * a.batch]
            return np.asarray(feats[ids, :T], dtype=np.float32), y[ids]

    model = keras.Sequential([
        keras.Input((T, FEAT_DIM)),
        layers.LSTM(512, dropout=0.5),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(2, activation="softmax"),
    ])
    model.compile(optimizer="rmsprop", loss="categorical_crossentropy", metrics=["accuracy"], jit_compile=False)
    tag = f"{a.val}_b{a.batch}_e{a.epochs}_seed{a.seed}" + ("" if a.fold is None else f"_fold{a.fold}")
    run = out / "runs" / tag
    run.mkdir(parents=True, exist_ok=True)
    best = str(run / "best.weights.h5")
    # shuffle=False: the original generator replays the same batches in the same order.
    model.fit(Batches(fit), validation_data=Batches(val), epochs=a.epochs, shuffle=False,
              callbacks=[keras.callbacks.ModelCheckpoint(best, save_best_only=True,
                                                         save_weights_only=True),
                         keras.callbacks.CSVLogger(str(run / "history.csv"))])
    model.save_weights(str(run / "final.weights.h5"))
    # The original code overwrites its best checkpoint with the last epoch, hence "final".
    for name in ("final", "best"):
        if name == "best":
            model.load_weights(best)
        ds = Batches(pred, drop_last=False)
        p = np.concatenate([np.asarray(model.predict_on_batch(ds[b][0])) for b in range(len(ds))])
        write_csv(run / f"clips_{name}.csv",
                  [{"child": rows[i]["child"], "label": rows[i]["label"], "p_asd": float(q)}
                   for i, q in zip(pred, p[:, 1])])
    print("saved to", run)


# ---------------------------------------------------------------- eval
def aggregate(clips, method):
    by = defaultdict(list)
    label = {}
    for r in clips:
        by[r["child"]].append(float(r["p_asd"]))
        label[r["child"]] = int(r["label"])
    out, fallback = [], 0
    for c in sorted(by):
        p = np.array(by[c])
        if method == "conf90":              # paper: drop clips with confidence <= 90%
            kept = p[np.maximum(p, 1 - p) > 0.9]
            if kept.size:
                p = kept
            else:
                fallback += 1
        out.append({"child": c, "label": label[c], "score": float(p.mean())})
    return out, fallback


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if not pos.size or not neg.size:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def metrics(children):
    y = np.array([int(r["label"]) for r in children])
    s = np.array([float(r["score"]) for r in children])
    h = (s > 0.5).astype(int)
    tp, tn = int(((h == 1) & (y == 1)).sum()), int(((h == 0) & (y == 0)).sum())
    fp, fn = int(((h == 1) & (y == 0)).sum()), int(((h == 0) & (y == 1)).sum())
    lo, hi = wilson(tp + tn, len(y))
    return {"n": len(y), "correct": tp + tn, "accuracy": (tp + tn) / len(y),
            "ci_low": lo, "ci_high": hi,
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "auc": auc(y, s)}


def cmd_eval(a):
    summary = defaultdict(list)
    for path in a.clips:
        path = Path(path)
        for method in ("conf90", "mean"):
            children, fallback = aggregate(read_csv(path), method)
            m = metrics(children)
            write_csv(path.with_name(f"{path.stem}_children_{method}.csv"), children)
            print(f"{path} [{method}]  " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items())
                + (f"  (children with no confident clip: {fallback})" if fallback else ""))
            summary[(path.name, method)].append(m["accuracy"])
    for (name, method), acc in summary.items():
        if len(acc) > 1:
            print(f"SUMMARY {name} [{method}] over {len(acc)} runs: mean={np.mean(acc):.4f} "
                  f"sd={np.std(acc, ddof=1):.4f} min={min(acc):.4f} max={max(acc):.4f}")


# ---------------------------------------------------------------- compare
def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def cmd_compare(a):
    A = {r["child"]: r for r in read_csv(a.a)}
    B = {r["child"]: r for r in read_csv(a.b)}
    assert A.keys() == B.keys(), "the two files cover different children"

    def ok(r):
        return (float(r["score"]) > 0.5) == (int(r["label"]) == 1)

    only_a = sum(ok(A[c]) and not ok(B[c]) for c in A)
    only_b = sum(ok(B[c]) and not ok(A[c]) for c in A)
    print(f"only A correct: {only_a}   only B correct: {only_b}   "
          f"exact McNemar p = {mcnemar_exact(only_a, only_b):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("--data", required=True)
    s.add_argument("--out", default="work")
    s.add_argument("--child-regex", help="regex with one group = child id, matched on relative path")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("features")
    s.add_argument("--out", default="work")
    s.add_argument("--batch", type=int, default=128)
    s = sub.add_parser("train")
    s.add_argument("--out", default="work")
    s.add_argument("--val", choices=["clip", "child"], default="clip")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--fold", type=int, choices=range(5), help="5-fold CV inside the 80 train children")
    s.add_argument("--epochs", type=int, default=120)  # Zenodo description
    s.add_argument("--batch", type=int, default=64)    # Zenodo description
    s = sub.add_parser("eval")
    s.add_argument("clips", nargs="+")
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    a = ap.parse_args(argv)
    {"inspect": cmd_inspect, "features": cmd_features, "train": cmd_train,
     "eval": cmd_eval, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
