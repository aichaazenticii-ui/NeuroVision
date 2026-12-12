"""Run the whole pipeline (video -> card -> LLM report -> factual check) on several TEST children.

    python batch_eval.py --data "C:\\...\\autism_data_anonymized" --nlp "C:\\...\\NeuroVision_NLP" --n 10 --repeats 1

- picks --n test children, half ASD half TD, with a fixed random seed (same children every run)
- true labels are shown in the table only; nothing is tuned or retrained
- writes batch_results.csv next to this script
Needs: work/ from motion.py extract, Ollama running, the report-generator folder (--nlp).
Add --dry-run to test the plumbing without Ollama (canned report, not a real LLM result).
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from motion import index_videos          # noqa: E402
from card_to_llm import convert          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--nlp", required=True, help="folder of the report generator (has main.py)")
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--repeats", type=int, default=1, help="LLM reports per child")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only", default=None, help="run only this child id, e.g. Subj_92")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

rows = [r for r in index_videos(a.data) if r["split"] == "test"]
kids = {}
for r in rows:
    kids.setdefault(r["child"], {"label": r["label"], "paths": []})["paths"].append(r["path"])
rng = random.Random(a.seed)
chosen = []
for lab in (1, 0):
    pool = sorted(c for c, v in kids.items() if v["label"] == lab)
    chosen += rng.sample(pool, min(a.n // 2, len(pool)))
if a.only:
    chosen = [c for c in kids if c.split("/")[-1] == a.only]
    if not chosen:
        raise SystemExit(f"{a.only} is not a test child")
print(f"{len(chosen)} test children chosen")
rep_dir = HERE / "work" / "batch_reports"
rep_dir.mkdir(parents=True, exist_ok=True)

nlp = Path(a.nlp).resolve()
sys.path.insert(0, str(nlp))
os.chdir(nlp)                                  # the report generator uses relative paths
from src.data_loader import load_screening_data                          # noqa: E402
from src.llm_analyst import generate_screening_insights                  # noqa: E402
from input_validation import validate_screening_data                     # noqa: E402
from factual_evaluation import evaluate_factual_consistency              # noqa: E402

card_dir = HERE / "work" / "batch_cards"
card_dir.mkdir(parents=True, exist_ok=True)


def canned(d):
    s = d["screening_result"]
    lines = [f"The screening model predicted {s['prediction']} with a confidence score of {s['confidence']}."]
    lines += [f"- {k} (SHAP value: {v}) ({d['feature_types'][k]})." for k, v in d["shap_explanation"].items()]
    return "\n".join(lines)


out = []
for c in chosen:
    cid = c.split("/")[-1]
    card_path = card_dir / f"{cid}.json"
    subprocess.run([sys.executable, str(HERE / "predict_video.py"), "--videos", *kids[c]["paths"],
                    "--out", str(card_path), "--work", str(HERE / "work")],
                   check=True, capture_output=True, cwd=str(HERE))
    data = convert(json.loads(card_path.read_text(encoding="utf-8")))
    llm_in = card_dir / f"{cid}_llm_input.json"
    llm_in.write_text(json.dumps(data, indent=2), encoding="utf-8")
    data = load_screening_data(str(llm_in))
    validate_screening_data(data)
    truth = "ASD" if kids[c]["label"] == 1 else "TD"
    for rep in range(a.repeats):
        report = canned(data) if a.dry_run else generate_screening_insights(data)
        (rep_dir / f"{cid}_run{rep + 1}.txt").write_text(report, encoding="utf-8")
        fc = evaluate_factual_consistency(data, report)
        bad = [k for k, v in fc["details"].items() if not v]
        out.append({"child": cid, "true_label": truth, "predicted": data["screening_result"]["prediction"],
                    "p_asd": data["probability_asd"], "repeat": rep + 1,
                    "correct_facts": fc["correct_facts"], "total_facts": fc["total_facts"],
                    "factual_score": round(fc["factual_score"], 3),
                    "misattribution_free": fc["details"].get("no_misattribution_to_child", ""),
                    "failed_checks": ";".join(bad)})
        print(f"{cid:10s} true {truth:3s} pred {out[-1]['predicted']:3s} P={out[-1]['p_asd']:.3f}  "
              f"facts {fc['correct_facts']}/{fc['total_facts']}  {('FAILED: ' + ';'.join(bad)) if bad else ''}",
              flush=True)

path = HERE / "batch_results.csv"
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
n = len(out)
perfect = sum(r["factual_score"] == 1.0 for r in out)
mean = sum(r["factual_score"] for r in out) / n
pred_ok = sum(r["true_label"] == r["predicted"] for r in out)
print(f"\nreports: {n}   perfectly consistent: {perfect}/{n}   mean factual score: {mean:.3f}")
print(f"(model prediction matched the true label in {pred_ok}/{n}; this is NOT re-evaluation, just context)")
print("saved", path)
