import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Review Insights", layout="wide")

st.title("GenAI‑Powered Product Review Insights")

processed = st.file_uploader("Upload processed parquet (or use sample)", type=["parquet"])
if processed is None:
    df = pd.read_parquet("data/processed.parquet")
else:
    df = pd.read_parquet(processed)

col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews", f"{len(df):,}")
col2.metric("Positive %", f"{(df['sentiment_label'].eq('POSITIVE').mean()*100):.1f}%")
col3.metric("Avg Sentiment Score", f"{df['sentiment_score'].mean():.3f}")

fig = px.histogram(df, x="sentiment_score", nbins=30, title="Sentiment Score Distribution")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Sample Rows")
st.dataframe(df.head(50))
