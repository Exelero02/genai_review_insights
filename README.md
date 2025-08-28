# GenAI-Powered Product Review Insights

Turn raw product reviews into **summaries** and **sentiment insights** with fully local, open-source models.  
This repo includes a batch **pipeline** (Hugging Face Transformers) and a **Streamlit** dashboard for quick exploration.

> No paid APIs required. Runs on CPU by default; GPU optional.

---

## ✨ What it does

- **Summarizes** each review (BART family model).
- **Classifies sentiment** (DistilBERT SST-2).
- Produces a **processed dataset** (`parquet`) with per-review predictions.
- Computes **product-level aggregates**.
- **Streamlit dashboard** shows KPIs, distributions, and sample rows.

---

1) Install dependencies
```bash
pip install -r requirements.txt
```
2) Run the pipeline (generate outputs)
```bash
python src/pipeline.py --input data/sample_reviews.csv --out data/processed.parquet
```
3) Launch the dashboard
```bash
streamlit run app_streamlit.py
```

---

🧾 Input data schema

CSV with columns:
-review_id — unique id per review
-product_id — product/group id
-review_text — the raw text

---

📊 Dashboard 
Total Reviews — count of processed rows.
Positive % — share of reviews predicted as POSITIVE.
Avg Sentiment Score — the model’s confidence in its predicted label, averaged across reviews.

---

🛠 Troubleshooting
FileNotFoundError: data/processed.parquet
Run the pipeline first:
```bash
python src/pipeline.py --input data/sample_reviews.csv --out data/processed.parquet
```
