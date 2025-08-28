# GenAI‑Powered Product Review Insights (Open‑Source)

Summarize and classify product reviews with local open‑source models. View insights in a Streamlit dashboard.

## Run
```bash
pip install -r requirements.txt
python src/pipeline.py --input data/sample_reviews.csv --out data/processed.parquet
streamlit run app_streamlit.py
```

## What this shows
- LLM summarization (`facebook/bart-large-cnn`) and sentiment classification (`distilbert-base-uncased-finetuned-sst-2-english`).
- Batch inference + caching to avoid repeat downloads.
- Business-facing dashboard with KPIs and drilldowns.
