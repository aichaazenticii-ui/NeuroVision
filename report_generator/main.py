import os
import sys
import json
import time
from factual_evaluation import evaluate_factual_consistency
from evaluation import evaluate_report
from datetime import datetime
from input_validation import validate_screening_data

import config

from src.data_loader import load_screening_data
from src.llm_analyst import (
    generate_screening_insights,
    parse_screening_sections,
    has_shap_information
)
from src.report_builder import build_screening_pdf


def main(json_path=None):

    json_path = json_path or "screening_data.json"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = os.path.join(
        config.OUTPUT_DIR,
        f"neurovision_report_{timestamp}.pdf"
    )

    print("\n=== NeuroVision Report Generator ===\n")

    print("[1/4] Loading screening data...")
    try:#محاولة قراءة الملف
        data = load_screening_data(json_path)

    except FileNotFoundError:
        print(f"Input file not found: {json_path}")
        return None

    except json.JSONDecodeError:#اكتشاف عدم وجود الملف
        print("Invalid JSON file format.")
        return None#اكتشاف عدم وجود الملف
        
    try:#محاولة تنفيذ التحقق
        validate_screening_data(data)
        print("Input validation passed.")
    except ValueError as error:#التقاط خطأ التحقق،،،،،As erroreتخزين رسالة الخطأ
        print(f"Input validation failed: {error}")
        return None#إيقاف الدالة دون إنشاء التقرير
    print("[2/4] Generating LLM explanation...")
    start = time.time()

    MAX_TRIES = 3          # regenerate if the automatic fact check fails
    attempts = 0
    while True:
        raw_insights = generate_screening_insights(data)
        attempts += 1
        check = evaluate_factual_consistency(data, raw_insights)
        if check["factual_score"] == 1.0 or attempts >= MAX_TRIES:
            break
        failed = [k for k, v in check["details"].items() if not v]
        print(f"  Fact check failed ({', '.join(failed)}); regenerating ({attempts}/{MAX_TRIES})...")
    if check["factual_score"] < 1.0:
        print(f"  WARNING: report still has inconsistencies after {attempts} attempts.")

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f} seconds")

    print("[3/4] Organizing report sections...")
    sections = parse_screening_sections(raw_insights)
    prediction = data["screening_result"]["prediction"]
    confidence = data["screening_result"]["confidence"]

    sections["screening_result"] = (
        f"The screening model predicted {prediction} "
        f"with a confidence score of {confidence}. "
        "This is not a medical diagnosis."
    )
    if not has_shap_information(data):
        sections["prediction_explanation"] = (
            "The available SHAP information is insufficient "
            "to reliably explain the model prediction."
        )
    info = data.get("model_info", {})
    if data.get("limitations"):
        text = " ".join(data["limitations"]).replace(" (see model_info)", "")
        if info:
            text += (f" On {info.get('children_in_test')} unseen children the model reached accuracy "
                     f"{info.get('test_accuracy')} and AUC {info.get('test_auc')}, which is modest.")
        text += (" The confidence score is not a clinical probability. "
                 "SHAP values explain model contributions, not clinical causation. "
                 "This report is not a medical diagnosis.")
    else:
        text = ("The screening result is based on limited behavioral observations. "
                "The confidence score does not represent a clinical probability. "
                "SHAP values explain model contributions, not clinical causation. "
                "This report is not a medical diagnosis.")
    sections["limitations"] = text
    if not has_shap_information(data):
        sections["limitations"] += (
            " The available SHAP information is insufficient "
            "to reliably interpret feature contribution directions."
        )
    print("[4/4] Building PDF report...")
    build_screening_pdf(data, sections, output_path)

    print(f"\nReport complete: {output_path}")
    

    reference_files = {
        "TEST_001": "reference_report_asd.txt",
        "TEST_002": "reference_report.txt"
    }

    reference_path = reference_files.get(data["case_id"])
    scores = {}
    if reference_path:
        with open(reference_path, "r", encoding="utf-8") as file:
            reference = file.read()

        generated = raw_insights
        scores = evaluate_report(reference, generated)

        print("\n=== NLP Evaluation Results ===")

        for metric, score in scores.items():
            print(f"{metric}: {score:.4f}")
    else:
        print("No reference report available for this case.")


       
    print("\n=== Raw LLM Report ===")
    print(raw_insights)
    factual_results = evaluate_factual_consistency(data, raw_insights)# البيانات الاصليه من جوسون، النص الذي ولده اللاما  و القيمه مقارنه الحقائق

    print("\n=== Factual Consistency Results ===")

    for fact, correct in factual_results["details"].items():#عرض نتيجة التحقق لكل معلومه 
        print(f"{fact}: {correct}")

    print(f"Correct Facts: {factual_results['correct_facts']}")#عدد الحقايق المتطايقه 
    print(f"Total Facts: {factual_results['total_facts']}")#العدد الكلي للحقائق المتطابقه 
    print(f"Factual Score: {factual_results['factual_score']:.2%}") #عرض النتيجة كنسبه مئويه 
    evaluation_results = { #تجميع نتايج التقيم في قاموس واحد
        "case_id": data["case_id"],#حفظ رقم الحاله 
        "nlp_metrics": scores,#حفط نتايجRouge and bleu
        "generation_attempts": attempts,
        "factual_consistency": factual_results#حفظ نتايج مطابعه الحقائق
    }

    evaluation_path = os.path.join(#تحدي اسم الملف ومكان حفظه 
        config.OUTPUT_DIR,
        f"evaluation_{timestamp}.json"
    )

    with open(evaluation_path, "w", encoding="utf-8") as file: #W->فتح الملف للكتابه 
        json.dump(evaluation_results, file, indent=4)# كتابه بيانات داخل ملف جونسون،4ـ< ترتيب بيانات داخل المف بشكل واضح

    print(f"\nEvaluation saved: {evaluation_path}")
    return output_path


if __name__ == "__main__":
    json_file = sys.argv[1] if len(sys.argv) > 1 else None
    main(json_file)