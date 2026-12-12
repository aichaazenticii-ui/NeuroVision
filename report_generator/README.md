# Report generator (Haneen Alhazmi, with extensions)

Reads a screening JSON, asks a local LLM (Ollama, llama3.2:3b) for a four-section report,
builds a PDF and checks the report against the input (prediction, confidence, SHAP values,
attribution of recording/detection features, non-behaviour count). Retries up to 3 times.

    ollama pull llama3.2:3b
    pip install -r requirements.txt
    python main.py screening_data_child.json      # made by ../pipeline/card_to_llm.py

`screening_data.json` and `screening_data_td.json` are synthetic demonstration cases
(TEST_001, TEST_002) with reference reports for BLEU/ROUGE; they are not real children.
`src/data_loader.py`, `src/chart_builder.py` also contain code from the generic sales-report
template this project started from; the sales parts are unused.
