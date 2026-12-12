# إعادة إنتاج فرع الفيديو — Natraj et al. 2024

البيانات: https://zenodo.org/records/22641170 (CC BY 4.0)
الورقة: https://doi.org/10.1371/journal.pone.0308388
كود المؤلفين: https://github.com/AutismBrainBehavior/Video-Neural-Network-ASD-screening

**حالة الاختبار:** `inspect` و`features` و`train` و`eval` و`compare` جُرّبت على فيديوهات اصطناعية
مع بديل وهمي لـ Keras. لم تُجرّب على البيانات الحقيقية ولا على TensorFlow الحقيقي.
قارنت حساب AUC وWilson وMcNemar مع scikit-learn وSciPy.

## الهدف

| الرقم | مصدره | ممكن بالبيانات العامة؟ |
|---|---|---|
| 82.5% (فيديو + صوت) | الورقة | لا، الصوت والفيديو الأصلي غير منشورين |
| 80.0% (فيديو) | الورقة، على البيانات الكاملة | لا |
| **68.75% (55/80)** | صفحة Zenodo، أول 10 دقائق | هذا هو الهدف |

فاصل الثقة 95% (Wilson) لنتيجة 55/80 هو 57.9% – 77.8%.

## التشغيل (Google Colab مع GPU)

تحتاج TensorFlow/Keras حديث وOpenCV. ملف الخصائص حجمه حوالي 5.8 GB.

```bash
wget -O data.zip "https://zenodo.org/records/22641170/files/autism_data_anonymized.zip?download=1"
echo "699f30e05b8e009d83407b970fe6a52c  data.zip" | md5sum -c
unzip -q data.zip -d data

python asd.py inspect  --data data --out work
python asd.py features --out work          # قابل للاستئناف
for s in 0 1 2 3 4; do python asd.py train --out work --val clip --seed $s; done
python asd.py eval work/runs/clip_b64_e120_seed[0-9]/clips_final.csv

# إعدادات الكود والورقة، كتجربة ثانية معلنة من البداية
for s in 0 1 2 3 4; do python asd.py train --out work --val clip --seed $s --batch 625 --epochs 100; done
python asd.py eval work/runs/clip_b625_e100_seed[0-9]/clips_final.csv
```

المتوقع من `inspect`: ‏40 طفلاً لكل (split, label). وذكرت مسودة بحثية مستقلة 121 مقطعاً لكل طفل.
لم أستطع رؤية بنية الملف المضغوط، فإن توقف الأمر فاستخدم `--child-regex` أو أرسل لي مخرجاته.

لو انقطع Colab، احفظ مجلد `work` على Drive.

## ما يطابق كود المؤلفين

- إطار واحد في الثانية، ‏224×224، ‏VGG16 بدون الطبقات العليا (25088 خاصية)
- إطارات BGR تدخل `preprocess_input` مباشرة
- LSTM 512 (dropout 0.5) ثم Dense 512 ثم Dropout 0.5 ثم softmax، مع RMSprop
- تقسيم التحقق 80/20 على مستوى المقاطع (`--val clip`)
- أوزان آخر epoch (`clips_final.csv`)
- ‏batch 64 و120 epoch حسب صفحة Zenodo (الكود والورقة: 625 و100)

## أرشيف `Natraj_2024_analysis_code.zip`

فحصته: بصمته تطابق Zenodo، وملفاته مطابقة تماماً للمستودع (commit `b9ecee7`).
لا يحتوي سكربت تجميع ولا إعدادات 64/120. وملفات `.pyc` فيه (تاريخ مصدرها 2023-02-11)
تحمل نفس القيم: batch 625 و100 epoch وLSTM 512 وإطار كل 1000ms.

## ما يختلف أو غير معروف

- Keras حديث بدل TensorFlow 1.15، وترتيب التقسيم العشوائي ليس نفس ترتيب `train_test_split`.
- قاعدة التجميع للعينة العامة غير مذكورة في صفحة Zenodo. `eval` يطبع `conf90`
  (قاعدة الورقة) و`mean`. اعتمد `conf90` للمقارنة من البداية، ولا تختر الأعلى بعد رؤية النتيجة.
- إذا لم يكن للطفل أي مقطع بثقة أعلى من 90% يُستخدم متوسط كل مقاطعه (اختيار مني).
- كود المؤلفين لا يحدد ترتيب الملفات (`os.listdir`) ولا يثبّت بذرة TensorFlow.

## بروتوكول البنشمارك

1. ثبّت الـ 80 طفلاً في test ولا تلمسها أثناء التطوير.
2. طوّر بـ 5-fold على أطفال التدريب فقط:
   `for f in 0 1 2 3 4; do python asd.py train --val child --seed 0 --fold $f; done`
   ثم اجمع ملفات `clips_final.csv` الخمسة في ملف واحد (سطر عناوين واحد) وشغّل `eval` عليه.
3. اختر النموذج والعتبة وقاعدة التجميع من نتائج الـ CV فقط.
4. قيّم على test مرة واحدة، بعدة seeds، وأبلغ عن المتوسط والانحراف المعياري وAUC وفاصل الثقة.
5. قارن مع خط الأساس لنفس الأطفال:
   `python asd.py compare baseline_children.csv new_children.csv`

مع 80 طفلاً، يحتاج اختبار McNemar (p<0.05) على الأقل 6 أطفال يصححهم النموذج الجديد
دون أن يخسر أي طفل (p=0.031). خمسة لا تكفي (p=0.0625).

## تجارب لرفع الدقة (فرضيات لم تُختبر)

1. تجميع على مستوى الطفل: مقارنة mean وmedian وconf90 داخل CV.
2. نموذج خطي أو Random Forest على إحصاءات خصائص الجلسة كاملة (رخيص، ابدأ به).
3. Attention MIL على كل مقاطع الطفل بدل اعتبار كل مقطع عينة مستقلة.
4. معدل إطارات أعلى (مثلاً 8 fps) وفروق الحركة بين الإطارات.
5. استخراج نقاط المفاصل من ألوان الهيكل ثم ST-GCN أو CTR-GCN.
6. خصائص مجمدة من نموذج فيديو حديث (VideoMAE أو V-JEPA).
7. دمج أفضل نموذجين.

تحقق من الاختصارات: الفاحص ظاهر في الإطار، فقد يتعلم النموذج سلوكه أو ترتيب الغرفة.

## الرخص

- البيانات: CC BY 4.0 (تسمح بالاستخدام التجاري مع الإسناد).
- كود المؤلفين: `README.md` يقول CC BY-NC-ND 4.0 و`LICENSE.md` يقول CC BY-NC-SA 4.0. الاثنان غير تجاريين.
  `asd.py` مكتوب من جديد لكنه يحاكي إجراءهم؛ إن كان مشروعك تجارياً فراجع ذلك مع المؤلفين أو مختص.
- بيانات أطفال: لا تحاول التعرف على أحد، ولا تستخدم النموذج للتشخيص.
