def validate_screening_data(data: dict): #اسم دالهالتحقق من اللباانات

    if not isinstance(data, dict):# التاكد من ان االبانات على هيئه  قاموس
        raise ValueError("Invalid JSON structure.")

    required_fields = [# قايمه الحقول الاساسيه المطلوبه 
        "case_id",
        "screening_result"
    ]

    for field in required_fields:# المرور على الحقول  واحدا تلو الاخر 
        if field not in data:# التحقق من وجود كل حقل
            raise ValueError(f"Missing required field: {field}")# اظهارر سراله خطا عند وجود بيانات ناقصه 

    result = data["screening_result"]# استخراج نتيجة الفحص 

    if not isinstance(result, dict):# التاكدم ن ان النتيجة هلى هيئّ قاموس
        raise ValueError("Invalid screening result.")

    prediction = result.get("prediction")# استخراج التصنيف 
    confidence = result.get("confidence")# استخراج نسبه الثقه 

    if prediction not in ["ASD", "TD"]:# رفض اي تصنيف غير معتمد 
        raise ValueError("Invalid screening prediction.")

    if type(confidence) not in (int, float):# التاكد من ان نسبه الثقه رقم 
        raise ValueError("Confidence must be a number.")

    if not 0 <= confidence <= 1: # اتاكد من نسبه الثقه ضمن  النطاق الصحيح
        raise ValueError("Confidence must be between 0 and 1.")



    movements = data.get("movements", {})  # optional: measurement-based cards have no behaviour counts

    if not isinstance(movements, dict):
        raise ValueError("Invalid movements.")

    for name, count in movements.items():

        if type(count) is not int:
            raise ValueError(f"Invalid movement count: {name}")

        if count < 0:
            raise ValueError(f"Negative movement count: {name}")

    shap_values = data.get("shap_explanation", {}) #data get-> استخراح بيانات SHAP او قاموس فارغ اذا لم تتوفر

    if not isinstance(shap_values, dict):#التاكد من ان بيانات على هيئه قاموس 
        raise ValueError("Invalid SHAP structure.")

    for feature, value in shap_values.items():#استخراج اسم الخاصيه وقيمه مساهمتها 

        if type(value) not in (int, float):#السماح ب الاعدا الصحيحه والعشريه 
            raise ValueError(f"Invalid SHAP value: {feature}")

        if not float("-inf") < value < float("inf"):#رفض القيم غير المحدودة وغير الصالحة مثل NaN
            raise ValueError(f"Non-finite SHAP value: {feature}")
    return True# نجاح التحقق الاولي