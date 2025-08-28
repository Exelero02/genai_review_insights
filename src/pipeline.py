import argparse
import pandas as pd
import numpy as np
import os
from transformers import pipeline as hf_pipeline
from tqdm import tqdm
from typing import List
from config import ModelConfig, PipelineConfig

def load_reviews(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # review_id, product_id, review_text
    assert {"review_id","product_id","review_text"}.issubset(set(df.columns)), \
        "CSV must have review_id, product_id, review_text"
    return df

def run_inference(df: pd.DataFrame, mcfg: ModelConfig, pcfg: PipelineConfig) -> pd.DataFrame:
    # Load pipelines
    summarizer = hf_pipeline("summarization", model=mcfg.summarizer_model, device=0 if mcfg.device=="cuda" else -1)
    sentiment = hf_pipeline("sentiment-analysis", model=mcfg.sentiment_model, device=0 if mcfg.device=="cuda" else -1)

    if pcfg.max_samples:
        df = df.iloc[:pcfg.max_samples].copy()

    summaries: List[str] = []
    s_labels: List[str] = []
    s_scores: List[float] = []

    for txt in tqdm(df["review_text"].tolist(), desc="Inferencing"):
        # Summarize each review (long reviews handled by truncation/auto chunking)
        try:
            s = summarizer(txt, max_length=130, min_length=30, do_sample=False)[0]["summary_text"]
        except Exception:
            s = txt[:200]
        # Sentiment
        try:
            res = sentiment(txt)[0]
            s_labels.append(res["label"])
            s_scores.append(float(res["score"]))
        except Exception:
            s_labels.append("NEUTRAL")
            s_scores.append(0.5)

        summaries.append(s)

    out = df.copy()
    out["summary"] = summaries
    out["sentiment_label"] = s_labels
    out["sentiment_score"] = s_scores
    return out

def aggregate_product_level(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby("product_id")
          .agg(
              n_reviews=("review_id","count"),
              pos_share=("sentiment_label", lambda x: (x=="POSITIVE").mean() if len(x) else np.nan),
              avg_score=("sentiment_score","mean")
          )
          .reset_index()
    )
    return agg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/sample_reviews.csv")
    ap.add_argument("--out", type=str, default="data/processed.parquet")
    args = ap.parse_args()

    mcfg = ModelConfig()
    pcfg = PipelineConfig()

    df = load_reviews(args.input)
    out = run_inference(df, mcfg, pcfg)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_parquet(args.out, index=False)
    agg = aggregate_product_level(out)
    agg.to_parquet(args.out.replace(".parquet","_agg.parquet"), index=False)
    print(f"Wrote {args.out} and *_agg.parquet")

if __name__ == "__main__":
    main()
