# NeuroVision: explainable ASD screening from skeleton videos (research prototype)

**NOT a diagnostic tool.** Course project. Skeleton videos in, an evidence card (prediction + SHAP) out, and a
language-model report written from that card and checked against it.

```
skeleton video(s) -> motion.py (features) -> logistic regression -> exact linear SHAP
   -> JSON evidence card (predict_video.py) -> card_to_llm.py -> LLM report (Ollama, llama3.2:3b)
   -> factual-consistency check (incl. "no recording artefact blamed on the child")
```

## Honest results

Data: public OpenPose-ADOS subsample (Zenodo record 22641170, Natraj et al. 2024, PLOS ONE e0308388),
80 training / 80 test children. The test set was used **once**.

| Model | Test accuracy | Notes |
|---|---|---|
| Replication of the paper's VGG16-LSTM (1 frame/s, 5 s clips) | 63.25% +/- 3.0 (5 seeds) | paper reports 68.75% with 25 FPS on full recordings; difference is within noise at n = 80 |
| **Explainable model (this repo)**: logistic regression C=0.1, recording context + 90 movement features | **56.25%** (45/80, 95% CI 45.3-66.6%), AUC 0.646 | cross-validated AUC on training children 0.651 |

With 80 test children the 95% interval is about +/-10 points, so these numbers are not reliably different from each other.

### Main finding: part of the signal is not behaviour
- Recording properties alone (number of people in the scene, share of empty frames, fps) separate the classes
  about as well as movement (CV AUC about 0.66 on training children).
- After adjusting for recording conditions, movement features lose most of their signal.
- Consequently every evidence card labels each feature with a type: `recording_context`, `detection_quality`,
  `movement`, `scene_geometry`. The report writer must never describe the first two as something the child did.
- Example: for Subj_81 (predicted ASD-like, 0.727) all five of the strongest features are recording/detection
  properties. A TD test child was also predicted ASD-like (0.781), again driven by detection and recording features.

## Repository layout

- `pipeline/` video features, classifier, SHAP, evidence cards, batch evaluation
- `replication_vgg16_lstm/` replication kit for Natraj et al. (VGG16 + LSTM)
- `report_generator/` LLM report, PDF, factual-consistency checker
- `examples/` example cards, reports and the 10-child results (add yours)

Paper: see the project paper (link to be added). Status: work in progress, continuing until performance is satisfactory.

## Run it

Run the pipeline commands from inside `pipeline/`.


```
pip install -r requirements.txt            # pipeline;  report_generator/ has its own requirements.txt
python motion.py extract --data <dataset folder> --out work          # features, once
python final.py                                                       # trains + evaluates once (refuses to run twice)
python predict_video.py --videos <folder with one child's clips> --out card.json
python card_to_llm.py card.json screening_data_child.json
# then: cd ../report_generator && python main.py ../pipeline/screening_data_child.json   (Ollama running)
```

Only rendered OpenPose skeleton videos (as in the Zenodo data) are supported. Ordinary RGB video is not.
Fewer than about 10 clips of a child gives a warning in the card (training children have about 120).

## Files
- `motion.py` feature extraction from colour-coded skeleton videos; `sensitivity.py`, `qc_check.py` shortcut analyses
- `final.py` pinned model, single test evaluation, 80 JSON cards
- `predict_video.py` one child to one card; `card_to_llm.py` card to report-generator input
- report generator (LLM prompt, PDF, `evaluation.py`, `factual_evaluation.py`, `input_validation.py`)

## Limitations
- Modest accuracy; 80 test children; clip-level sampling at 1-5 Hz rather than the 25 FPS of the original paper.
- Features describe the whole scene (child, examiner, caregivers), not the child alone.
- LLM wording varies between runs; facts (prediction, confidence, SHAP values) are checked automatically, but the
  attribution check is keyword-based and can miss paraphrases.
- Report consistency was checked on 10 test children: 9 of 10 reports fully consistent (mean score 0.988). The failure (Subj_92, borderline P = 0.471) had the LLM invert the prediction in 3 of 5 repeated runs; a retry loop reduces but does not remove this, and the PDF builds the result sentence from the data. Ten children is not a general guarantee.

## Data and licences
Data: CC BY 4.0 (Zenodo 22641170), not included here. The analysis code of Natraj et al. is CC BY-NC-SA 4.0 and
OpenPose is for non-commercial research: this project is for academic, non-commercial use only.

---

# نيوروفيجن: فحص توحّد قابل للتفسير من فيديوهات الهياكل العظمية (نموذج بحثي)

**ليست أداة تشخيص.** مشروع مقرر. يدخل فيديو هيكل عظمي ويخرج كرت أدلة (تنبؤ + SHAP)، ثم يكتب نموذج لغوي تقريراً
من الكرت ويُفحص التقرير آلياً مقابل الكرت.

## النتائج بصراحة
- تكرار نموذج الباحثين VGG16-LSTM: دقة الاختبار **63.25%** (±3.0). الدراسة تذكر 68.75% بإعداد 25 FPS على تسجيلات كاملة، والفرق
  ضمن الضجيج الإحصائي عند 80 طفلاً.
- النموذج المفسَّر (انحدار لوجستي + SHAP): دقة **56.25%** (45 من 80)، AUC = 0.646. استُخدم الاختبار مرة واحدة.
- **اكتشاف رئيسي:** جزء من الإشارة سياق تسجيل (عدد الأشخاص، الإطارات الفارغة) وجودة كشف أجزاء الجسم، وليس سلوك الطفل. لذلك
  تُصنَّف كل ميزة في الكرت، ولا يجوز للتقرير نسب `recording_context` أو `detection_quality` إلى الطفل.
- في الأمثلة: Subj_81 (تنبؤ ASD، 0.727) وطفل TD صُنّف ASD (0.781) كانت أقوى أدلتهما من سياق التسجيل وجودة الكشف.

## القيود
دقة متواضعة، 80 طفلاً فقط، تقاطيع زمنية أقل من الدراسة الأصلية، والميزات تصف المشهد كله لا الطفل وحده. فحص الاتساق
نجح تماماً في 9 من 10 تقارير (أطفال من الاختبار)، وفشل تقرير واحد لطفل حدّي؛ عشرة أطفال لا تُعمَّم. للاستخدام الأكاديمي غير التجاري فقط.

Replication kit: `replication_vgg16_lstm/asd.py` is our own script (it needs TensorFlow/Keras and a GPU such as a Colab T4); it follows the architecture published by Natraj et al. for the public subsample. Check the authors' licence (CC BY-NC-SA 4.0) before reusing their code.
