# CosmeScan - cosmetic ingredient scanner (Checkly-style)
Upload or photograph a label -> OCR -> ingredient-section extraction and knowledge-base validation -> character-level ResNet1D + BiLSTM classifier -> ingredient labels and a simple demo score. The site also includes scan history, a product shelf, expiry reminders, and ingredient-list comparison.

## Run
1. `pip install -r requirements.txt`
2. The repository includes `dataset.csv` and an OCR checkpoint (`ocr.pt`). Train the ingredient classifier with `python train.py`; this writes `model.pt` and held-out evaluation results to `metrics.json`.
3. `python app.py` -> open http://localhost:8000 (for deployment, use a production WSGI server behind HTTPS).

EasyOCR is selected automatically when installed and lazily downloads its pretrained weights on first use. Set `COSMESCAN_OCR_ENGINE=custom` to run the included CRNN instead, or `COSMESCAN_OCR_ENGINE=easyocr` to require EasyOCR explicitly. The custom OCR model remains available for experiments.

To compare OCR on a fixed set of labeled package photos, create a CSV with `image_path,ground_truth` columns. `image_path` can be absolute or relative to the CSV file; `ground_truth` should contain the exact ingredient-section text. Run `python compare_ocr.py labels.csv` to report character error rate, word error rate, exact-match rate, and latency for both engines. Use the same held-out real-label benchmark for both engines; the repository's synthetic OCR validation data is not evidence of real-package accuracy.

If `model.pt` is absent, the backend uses a fuzzy knowledge-base fallback. Scans are only analyzed when at least one extracted ingredient matches the illustrative knowledge base; unrecognized text is rejected rather than being given an unrated result. The knowledge base is limited and is not a comprehensive cosmetic ingredient registry.

The results page lists all nine synthetic concern categories separately from categories predicted for a specific scan: endocrine/hormone effects, skin irritation/contact dermatitis, allergic reactions, possible cancer concern, reproductive/developmental toxicity, organ toxicity, respiratory irritation/asthma, eye irritation, and acne/clogged pores. These labels are illustrative, not diagnoses or claims that a product causes a condition.

## API
POST /api/scan (multipart `image`) | POST /api/analyze {"text": "..."} | GET /api/health

## Important limitations
`dataset.csv` is synthetic: it contains spelling/OCR-like variations and illustrative labels generated from `kb.py`. The labels, risk score, and model have not been clinically or scientifically validated; the test split holds out entire canonical ingredient names to avoid near-duplicate leakage, but it does not establish real-world accuracy. Results are educational/demo output only, are not diagnoses or medical advice, and must not be used to claim that an ingredient causes a disease or is harmful at a product's actual concentration. Verify ingredients with qualified sources and consult a clinician about personal health concerns.
