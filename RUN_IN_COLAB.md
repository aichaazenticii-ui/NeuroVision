# Running NeuroVision in Google Colab.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aichaazenticii-ui/NeuroVision/blob/main/NeuroVision_Colab.ipynb)

> **NOT a diagnostic tool.** Academic, non-commercial research prototype.


### Requirements
A Google account, about 3 GB free in Google Drive (2.1 GB dataset + results; the optional VGG16-LSTM replication needs another 5.8 GB). Nothing to install locally.

### Steps
1. Open the notebook with the badge above (or `File ▸ Upload notebook` in Colab).
2. `Runtime ▸ Change runtime type ▸ T4 GPU` (speeds up the LLM; required only for section 10).
3. Adjust the **Settings** cell if needed.
4. `Runtime ▸ Run all`, and allow Google Drive access when asked.
5. Results download as `neurovision_outputs.zip` and stay in `MyDrive/NeuroVision/work`.

Section 3 is a quick demo that needs no dataset (example card → LLM report → PDF → factual check).
Sections 4–9 download the public Zenodo data and run the full pipeline: feature extraction (once, 30–90 min),
shortcut analyses, the single test evaluation (`final.py`), and one child's videos → evidence card → PDF report.
Sections 9 and 10 are optional and switched off by default.

### Data and licences
Data: CC BY 4.0, [Zenodo 22641170](https://zenodo.org/records/22641170) (Natraj et al. 2024, PLOS ONE e0308388).
The authors' analysis code is CC BY-NC-SA 4.0 and OpenPose is for non-commercial research. This project is for academic, non-commercial use only.
