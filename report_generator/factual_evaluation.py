def extract_expected_facts(data): #داله استخراج الحقائق الاصليه 

    facts = {
        "prediction": data["screening_result"]["prediction"], # استخراج نتيجة التصنيف ASD ANd TD
        "confidence": data["screening_result"]["confidence"] #استخراج درجة الثقه
    }

    for movement, count in data["movements"].items(): #استخراج الحركات و اعدادها
        facts[movement] = count

    for feature, value in data.get("shap_explanation", {}).items(): #استخراج قيم ال SHAP
        facts[f"shap_{feature}"] = value

    return facts #ارجاع المعلومات 
import re



def check_prediction(data, report):

    expected = data["screening_result"]["prediction"] #نتيجة التصنيف الاصليه من جوسون

    match = re.search( #البحث عن التصنيف المذكور بعد كلمه predicted  في التقرير
r'predicted\s+(?:a\s+diagnosis\s+of\s+)?["\']?(ASD|TD)\b',        report,
        re.IGNORECASE
    )

    if match:
        return match.group(1).upper() == expected.upper()

    return False
def check_confidence(data, report):

    expected = data["screening_result"]["confidence"] # درجة الثقه الاصليه من جوسون

    match = re.search(  # البحث عن درجة الثقه داخل التقرير
r'confidence(?:\s+(?:score|level))?\s*(?:of|:|=)?\s*(\d+(?:\.\d+)?)\s*(%)?',        report,
        re.IGNORECASE
    )

    if match:
        actual = float(match.group(1)) # درجة الثقه المستخرجة من. التقرير

        if match.group(2):
            actual = actual / 100 # تحويل النسبه المئويه الى عدد عشري

        return abs(actual - expected) < 0.0001  # حسب الفرق بين القيمتين 

    return False # ارجاه نتيجة المقارنه 

def check_movements(data, report):
    report = report.replace("_", " ")

    results = {} #انشاء قاموس لتخزين نتايج التحقق

    for movement, expected in data["movements"].items(): #المرور في حميع الحركات الموجوده في جوسون

        name = movement.replace("_", " ") # تحويل اسم الحركه الى كلمات مفصوله بمسافات 

        pattern = (# تحدييد نمط البحث عن العدد واسم الحركه 
            r"\b(\d+)\s+" +
            re.escape(name.rstrip("s")) +
            r"s?\b"
        )

        match = re.search(pattern, report, re.IGNORECASE)# البحص عنن الحركه وعددها في التقرير 
        if not match:
            alternative_pattern = (
                r"\b" + re.escape(name.rstrip("s")) +
                r"s?\s*:\s*(\d+)\b"
            )

            match = re.search(
                alternative_pattern,
                report,
                re.IGNORECASE
            )
        if match:
            actual = int(match.group(1)) # تحويل العدد المستخخرج من النص الى عدد صحيح 
            results[movement] = actual == expected # مقارنه العدد الموجود في التقرري ب العدد الاصلي 
        else:
            results[movement] = False 

    return results #   لجميع الحركات ارجاع نتايج التحقق

def check_shap_values(data, report):

    results = {}#تخزين نتايج التحقق

    for feature, expected in data.get("shap_explanation", {}).items():# قراء قيم HSAP الاصليه من جوسون
# for عشان االمرور على جميع الخصائص
        name = feature.replace("_", " ")

        pattern = (
            r"\b" +
            re.escape(name.rstrip("s")).replace(r"\ ", r"[\s_]+") +
            r"s?\s*\(\s*SHAP\s+value\s*:?\s*"
            r"([+-]?\d+(?:\.\d+)?)"
            r"\s*(?:,[^)]*)?\)"
        )                                # تحديد نمط البحث عن اسم الخاصيه وقيمه SHAP
            
        match = re.search(pattern, report, re.IGNORECASE)

        if match:
             #folat->تحويل القيمه المستخرجة الي عدد عشري
         actual = float(match.group(1))
         results[feature] = abs(actual - expected) < 0.0001 
            #abs->  مقارنه القميه المستخرجه بالقميه الاصليه 
        else:
           results[feature] = False

    return results
NON_BEHAVIOUR = ("recording_context", "detection_quality")
CHILD_ATTRIBUTION = re.compile(
    r"\b(the child|child's|children's|child (?:showed|exhibited|displayed|moved|made|had|did)|"
    r"his |her |their (?:movement|behaviou?r|body|arm|head))", re.IGNORECASE)


def check_no_misattribution(data, report):
    """True if no report line about a recording_context / detection_quality feature
    describes it as something the child did. Needs 'feature_types' in the input JSON."""
    types = data.get("feature_types", {})
    for line in report.split("\n"):
        low = line.lower().replace("_", " ")
        for feature, kind in types.items():
            if kind in NON_BEHAVIOUR and feature.replace("_", " ").lower() in low:
                if CHILD_ATTRIBUTION.search(line):
                    return False
    return True


COUNT_SENTENCE = re.compile(
    r"out of the\s+(\d+)\s+(?:listed\s+)?features,?\s+(\d+)\s+(?:are|is)", re.IGNORECASE)


def check_nonbehaviour_count(data, report):
    """If the report states 'Out of the N features, X are recording_context or detection_quality',
    X and N must match feature_types. Returns None when the report has no such sentence."""
    types = data.get("feature_types", {})
    m = COUNT_SENTENCE.search(report)
    if not types or not m:
        return None
    n = len(types)
    x = sum(t in NON_BEHAVIOUR for t in types.values())
    return int(m.group(1)) == n and int(m.group(2)) == x


def evaluate_factual_consistency(data, report):

    results = { #تخزين نتايج التحقق من التصنيف و الثقه 
        "prediction": check_prediction(data, report),
        "confidence": check_confidence(data, report)
    }

    results.update(check_movements(data, report)) # اضافه ننتياج التحقق من الحركات 
    if data.get("feature_types"):
        results["no_misattribution_to_child"] = check_no_misattribution(data, report)
        count_ok = check_nonbehaviour_count(data, report)
        if count_ok is not None:
            results["nonbehaviour_count_correct"] = count_ok

    shap_results = check_shap_values(data, report)#تخزين نتايج التحقق من SHAP

    for feature, correct in shap_results.items():
        results[f"shap_{feature}"] = correct

    total = len(results)#حساب عدد الحقائق الكلي
    correct = sum(results.values()) #حساب عدد النتياج الصحيحه

    score = correct / total if total > 0 else 0 #حساب نسبه مطابقه الحقايق

    return { # ارجاع تفصيل  التقيمم والنتيجة النهائيه
        "details": results,
        "correct_facts": correct,
        "total_facts": total,
        "factual_score": score #حساب نسبه مطابقه الحقائق 
    }