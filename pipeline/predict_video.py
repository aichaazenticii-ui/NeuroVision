"""Video -> prediction -> SHAP explanation card (JSON) for the LLM report stage.

    python predict_video.py --videos clip1.mp4 clip2.mp4 ... --out card.json
    python predict_video.py --videos folder_with_one_child_clips --out card.json

Input: rendered OpenPose skeleton videos (the colour-coded videos of the Zenodo dataset),
all from ONE child. Needs work/motion.npz and work/clips.csv from `motion.py extract`.

It re-fits the pinned model (row 7: logistic regression C=0.1 on recording context +
movement features) on the 80 TRAINING children only. It never reads test labels and does
not touch final_test_metrics.json except to copy the already-reported test numbers.

Few clips: the dataset has ~120 clips per child. With fewer clips the "differs between
clips" features cannot be measured; they are replaced by the training average and the
card says so. Fewer than 10 clips => the card carries a clear warning.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from motion import CHANNELS, clip_features, child_table

REC = ["people", "empty", "fps"]
REC_NAMES = ["average number of people in the scene",
             "share of frames with nobody detected",
             "video frame rate (fps)"]
PART = {"neck_shoulders": "neck and shoulders", "arm_orange": "arm (segment 1)",
        "arm_green": "arm (segment 2)", "side_teal": "torso side / leg (segment 1)",
        "side_blue": "torso side / leg (segment 2)", "head": "head"}
AGG = {"mean_over_clips": "typical value across clips",
       "spread_over_clips": "how much it differs between clips",
       "p90_over_clips": "high end (90th percentile) across clips"}
MIN_CLIPS_OK = 10

LIMITATIONS = [
    "Screening-research output on skeleton videos from ADOS sessions; NOT a diagnosis.",
    "Cross-validated performance is modest (see model_info); individual outputs are uncertain.",
    "Measures describe the whole scene (child, examiner, caregivers), not the child alone.",
    "Recording context (number of people in the scene) and body-part visibility reflect how "
    "the video was recorded and detected, not what the child did.",
    "Features come from colour-based skeleton parts, a coarse measurement.",
]
LLM_RULES = [
    "Only mention features listed in top_features; do not invent other evidence.",
    "Features of type recording_context or detection_quality must NOT be described as child behaviour.",
    "Features of type movement and scene_geometry describe the whole scene, not the child alone.",
    "State the probability, the certainty_note, the model_info numbers and the limitations.",
    "Never present the output as a diagnosis.",
]


def parse(name):
    ch, kind, agg = name.split("|")
    return ch, kind, agg


def feature_type(name):
    if name in REC_NAMES:
        return "recording_context"
    ch = name.split("|")[0]
    if ch.startswith("visible_"):
        return "detection_quality"
    if ch.startswith("motion_") or ch == "body_speed":
        return "movement"
    return "scene_geometry"          # posture, distance between people


def plain_name(name):
    ch, kind, agg = parse(name)
    when = "within a clip: average level" if kind == "level" else "within a clip: how much it changes"
    if ch.startswith("motion_"):
        s = f"movement of the {PART[ch[7:]]}"
    elif ch.startswith("visible_"):
        s = f"how often the {PART[ch[8:]]} is detected"
    elif ch == "body_speed":
        s = "body speed (body heights per second)"
    elif ch == "posture_height_width":
        s = "posture (height-to-width ratio of the body)"
    else:
        s = "distance between the two closest people"
    return f"{s} ({when}); {AGG[agg]}"


def readable(name):
    return name if name in REC_NAMES else plain_name(name)


def child_vector(series):
    """Same aggregation as motion.child_table, for one child. series: clips x steps x channels."""
    ok = ~np.isnan(series)
    n = ok.sum(axis=1)
    mean = np.where(ok, series, 0).sum(axis=1) / np.maximum(n, 1)
    dev = np.where(ok, series - mean[:, None, :], 0)
    std = np.sqrt((dev ** 2).sum(axis=1) / np.maximum(n, 1))
    mean[n == 0] = np.nan
    std[n < 2] = np.nan
    feats = []
    for j in range(len(CHANNELS)):
        for v in (mean[:, j], std[:, j]):
            v = v[~np.isnan(v)]
            if not v.size:
                feats += [np.nan] * 3
            elif v.size == 1:                  # one clip: spread across clips is unmeasurable
                feats += [v[0], np.nan, v[0]]
            else:
                feats += [v.mean(), v.std(), np.percentile(v, 90)]
    return np.array(feats)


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


def group_of(name):
    return {"recording_context": "recording context", "detection_quality": "body-part visibility",
            "movement": "movement", "scene_geometry": "scene geometry"}[feature_type(name)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True, help="video files and/or folders (one child)")
    ap.add_argument("--out", default="card.json")
    ap.add_argument("--work", default="work")
    ap.add_argument("--id", default=None, help="child id to write in the card")
    a = ap.parse_args()

    paths = []
    for v in a.videos:
        p = Path(v)
        paths += sorted(p.rglob("*.mp4")) if p.is_dir() else [p]
    paths = [p for p in paths if p.is_file() and not p.name.startswith("._")]
    if not paths:
        raise SystemExit("No videos found")

    # --- the model: training children only, exactly as in final.py
    work = Path(a.work)
    import csv
    from collections import defaultdict
    ids_tr, X_tr, y_tr, names = child_table(work, "train")
    kids = defaultdict(list)
    with open(work / "clips.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                kids[r["child"]].append(r)
    Q_tr = np.array([[np.mean([float(r[k]) for r in kids[c]]) for k in REC] for c in ids_tr])
    X_tr = np.column_stack([Q_tr, X_tr])
    prep = fit_prep(X_tr)
    model = LogisticRegression(C=0.1, max_iter=5000).fit(transform(X_tr, prep), y_tr)
    names_all = REC_NAMES + list(names)

    # --- the new child
    feats, fps_l, empty_l, people_l, short = [], [], [], [], 0
    for p in paths:
        x, fps, n, empty, people = clip_features(p)
        if n == 0:
            print(f"skipped (unreadable): {p}")
            continue
        feats.append(x)
        fps_l.append(fps)
        empty_l.append(empty)
        people_l.append(people)
        short += n < x.shape[0]
    if not feats:
        raise SystemExit("No readable videos")
    series = np.stack(feats)
    x_new = np.concatenate([[np.mean(people_l), np.mean(empty_l), np.mean(fps_l)],
                            child_vector(series)])[None, :]
    z = transform(x_new, prep)
    coef, base = model.coef_[0], float(model.intercept_[0])
    shap = z[0] * coef
    logit = base + shap.sum()
    assert np.isclose(logit, model.decision_function(z)[0], atol=1e-8), "SHAP does not add up"
    p_asd = float(model.predict_proba(z)[0, 1])

    types = np.array([feature_type(n) for n in names_all])
    A_tr = np.where(np.isnan(X_tr), prep[0], X_tr)
    order = np.argsort(-np.abs(shap))[:5]
    total_abs = float(np.abs(shap).sum()) or 1.0
    by_group = {}
    for j in range(len(names_all)):
        g = group_of(names_all[j])
        by_group[g] = by_group.get(g, 0.0) + float(shap[j])
    non_behaviour = float(np.abs(shap[np.isin(types, ["recording_context", "detection_quality"])]).sum())

    n_clips = len(feats)
    notes = []
    if n_clips < MIN_CLIPS_OK:
        extra = (" The features that compare clips could not be measured with one clip and "
                 "were replaced by the training average." if n_clips == 1 else
                 " The features that compare clips are estimated from very few clips.")
        notes.append(f"Only {n_clips} clip(s) were given (training children have about 120)."
                     + extra + " Treat this output as a demonstration only.")
    if short:
        notes.append(f"{short} clip(s) were shorter than 4.8 s.")

    info = {}
    lock = work / "final_test_metrics.json"
    if lock.exists():
        m = json.loads(lock.read_text())
        info = {"cv_auc_training_children": round(m["cv_on_train"]["auc_mean"], 3),
                "test_accuracy": round(m["test"]["accuracy"], 3),
                "test_auc": round(m["test"]["auc"], 3), "children_in_test": m["test"]["n"]}

    card = {
        "child_id": a.id or paths[0].stem.split("_part_")[0],
        "input_info": {"n_clips": n_clips, "notes": notes},
        "prediction": "ASD-like pattern" if p_asd > 0.5 else "TD-like pattern",
        "probability_asd": round(p_asd, 3),
        "certainty_note": ("close to the decision boundary" if abs(p_asd - 0.5) < 0.1
                           else "moderately far from the decision boundary"),
        "top_features": [{
            "feature": names_all[j],
            "plain_name": readable(names_all[j]),
            "feature_type": str(types[j]),
            "value": None if np.isnan(x_new[0, j]) else round(float(x_new[0, j]), 4),
            "missing_replaced_by_training_average": bool(np.isnan(x_new[0, j])),
            "percentile_among_training_children": round(float(
                (A_tr[:, j] < (prep[0][j] if np.isnan(x_new[0, j]) else x_new[0, j])).mean() * 100)),
            "effect": "toward ASD-like" if shap[j] > 0 else "toward TD-like",
            "contribution_log_odds": round(float(shap[j]), 3)} for j in order],
        "contribution_by_group_log_odds": {g: round(v, 3) for g, v in by_group.items()},
        "share_of_explanation_from_recording_and_detection": round(non_behaviour / total_abs, 3),
        "model_info": info,
        "limitations": LIMITATIONS + notes,
        "rules_for_report_writer": LLM_RULES,
    }
    Path(a.out).write_text(json.dumps(card, indent=2))
    print(f"{card['child_id']}: {card['prediction']}  P(ASD) = {card['probability_asd']}  "
          f"({n_clips} clips)  -> {a.out}")
    for t in card["top_features"]:
        print(f"  {t['contribution_log_odds']:+.3f}  [{t['feature_type']}]  {t['plain_name']}")
    for n in notes:
        print("  WARNING:", n)


if __name__ == "__main__":
    main()
