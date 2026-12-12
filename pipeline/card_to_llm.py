"""Convert a predict_video.py card into the input JSON of Hanin's report generator.

    python card_to_llm.py card_test.json screening_data_child.json

Changes versus the card: short snake_case feature names (her factual checker matches
"name (SHAP value: x)" literally), shap_target_class / shap_output_scale filled in so the
LLM is allowed to explain SHAP, and every feature keeps its feature_type in "feature_types".
"movements" is left EMPTY on purpose: our features are measurements, not counted behaviours.
"""
import json
import re
import sys

PART = {"neck_shoulders": "neck_shoulders", "arm_orange": "arm_segment1", "arm_green": "arm_segment2",
        "side_teal": "torso_leg_segment1", "side_blue": "torso_leg_segment2", "head": "head"}
KIND = {"level": "avg_level", "variability": "variability"}
AGG = {"mean_over_clips": "typical", "spread_over_clips": "spread_between_clips", "p90_over_clips": "high_end"}


def short_name(f):
    if "|" in f["feature"]:
        ch, kind, agg = f["feature"].split("|")
        for pre, label in (("motion_", "movement_of_"), ("visible_", "detection_of_")):
            if ch.startswith(pre):
                base = label + PART[ch[len(pre):]]
                break
        else:
            base = {"body_speed": "body_speed", "posture_height_width": "posture_height_width_ratio",
                    "people_distance": "distance_between_people"}[ch]
        return f"{base}_{KIND[kind]}_{AGG[agg]}"
    return re.sub(r"[^a-z0-9]+", "_", f["feature"].lower()).strip("_")


def convert(card):
    p = card["probability_asd"]
    asd = card["prediction"].startswith("ASD")
    shap, types = {}, {}
    for f in card["top_features"]:
        k = short_name(f)
        shap[k] = f["contribution_log_odds"]
        types[k] = f.get("feature_type", "unknown")
    return {
        "case_id": card["child_id"],
        "movements": {},
        "screening_result": {"prediction": "ASD" if asd else "TD",
                             "confidence": round(p if asd else 1 - p, 3)},
        "shap_target_class": "ASD-like pattern",
        "shap_output_scale": "log-odds",
        "shap_explanation": shap,
        "feature_types": types,
        "probability_asd": p,
        "certainty_note": card["certainty_note"],
        "model_info": card["model_info"],
        "limitations": card["limitations"],
        "rules_for_report_writer": card.get("rules_for_report_writer", []),
    }


if __name__ == "__main__":
    out = convert(json.load(open(sys.argv[1], encoding="utf-8")))
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=2)
    print("wrote", sys.argv[2]); print(json.dumps(out["shap_explanation"], indent=1))
