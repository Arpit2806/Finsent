import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="FinSentAI Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 10px 0 5px 0;'>
            <span style='font-size:48px;'>📈</span><br>
            <span style='font-size:22px; font-weight:700; color:#1DB954;'>FinSentAI</span><br>
            <span style='font-size:12px; color:#aaa;'>AI-Driven Financial<br>News Sentiment Analysis</span>
        </div>
        <hr style='border-color:#333;'>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🗂️ Navigation")
    st.markdown(
        """
        <div style='font-size:13px; color:#ccc; line-height:2'>
        📌 <b>Home</b> — Project Overview<br>
        🧠 <b>LSTM vs BiLSTM</b> — Model Comparison<br>
        💬 <b>VADER vs FinBERT</b> — Sentiment Tools<br>
        🔮 <b>Live Prediction</b> — Try It Yourself
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border-color:#333;'>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style='font-size:12px; color:#888; text-align:center;'>
        <b>Student:</b> Arpit Saxena<br>
        <b>Program:</b> PGDM – RBA 24-26<br>
        <b>Guide:</b> Prof. Dr. P. V. Chandrika<br><br>
        <i>Capstone Project · 2026</i>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Main Content ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style='text-align:center; color:#1DB954; margin-bottom:4px;'>
        📊 AI-Driven Financial News Sentiment Analysis
    </h1>
    <p style='text-align:center; color:#aaa; font-size:16px;'>
        Stock Market Movement Prediction using NLP & Deep Learning
    </p>
    <hr>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("## 🎯 About This Project")
    st.markdown(
        """
        Financial markets are driven by information — and most of that information
        comes in the form of **unstructured text**: news articles, earnings reports,
        analyst commentary. This project uses **Natural Language Processing (NLP)**
        and **Deep Learning** to extract sentiment signals from financial headlines
        and assess their relationship to stock market movements.

        ### 🔬 Research Objectives
        - **Analyze** financial news using text analytics to extract market sentiment
        - **Classify** headlines as *Positive*, *Negative*, or *Neutral*
        - **Compare** rule-based (VADER) vs. transformer-based (FinBERT) sentiment tools
        - **Build** deep learning models (LSTM & BiLSTM) for sentiment classification
        - **Explore** the correlation between news sentiment and market direction
        - **Visualize** sentiment trends through an interactive dashboard

        ### 🏗️ Methodology Pipeline
        """
    )

    pipeline_steps = [
        ("📚", "Literature Review", "Study existing NLP + finance research"),
        ("🗃️", "Data Collection", "Financial PhraseBank (Kaggle) — 4,846 headlines"),
        ("🧹", "Text Preprocessing", "Tokenization, stop-word removal, normalization"),
        ("💬", "Sentiment Analysis", "VADER (rule-based) + FinBERT (transformer)"),
        ("🧠", "Deep Learning", "LSTM, BiLSTM + Attention with GloVe embeddings"),
        ("📊", "Visualization", "Dashboards, charts, confusion matrices"),
    ]

    for icon, title, desc in pipeline_steps:
        st.markdown(
            f"""
            <div style='display:flex; align-items:center; background:#1a1a2e;
                        border-left:3px solid #1DB954; padding:8px 12px;
                        margin:4px 0; border-radius:4px;'>
                <span style='font-size:20px; margin-right:12px;'>{icon}</span>
                <div>
                    <b style='color:#fff;'>{title}</b>
                    <span style='color:#aaa; font-size:12px;'> — {desc}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col2:
    st.markdown("## 📂 About the Dataset")

    # Load and display dataset stats
    try:
        df = pd.read_csv("data/all-data.csv", encoding="latin-1", header=None, names=["sentiment", "text"])
    except FileNotFoundError:
        # Fallback with known numbers
        df = pd.DataFrame({"sentiment": ["neutral"] * 2879 + ["positive"] * 1363 + ["negative"] * 604,
                           "text": [""] * 4846})

    st.markdown(
        """
        <div style='background:#1a1a2e; padding:16px; border-radius:10px; border:1px solid #333; margin-bottom:16px;'>
        <b style='color:#1DB954;'>Financial PhraseBank</b><br>
        <span style='color:#ccc; font-size:13px;'>
        Malo et al. (2014) · Widely used NLP benchmark<br>
        Source: Kaggle / Aalto University
        </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    vc = df["sentiment"].value_counts()
    total = len(df)

    metrics_cols = st.columns(3)
    for i, (label, color, emoji) in enumerate([
        ("neutral", "#3498db", "😐"),
        ("positive", "#2ecc71", "🟢"),
        ("negative", "#e74c3c", "🔴"),
    ]):
        with metrics_cols[i]:
            count = vc.get(label, 0)
            pct = count / total * 100
            st.markdown(
                f"""
                <div style='background:#111; border:1px solid {color}; border-radius:8px;
                            padding:12px; text-align:center;'>
                    <div style='font-size:22px;'>{emoji}</div>
                    <div style='font-size:20px; font-weight:700; color:{color};'>{count:,}</div>
                    <div style='font-size:11px; color:#aaa;'>{label.title()}</div>
                    <div style='font-size:11px; color:#777;'>{pct:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Pie chart
    fig = px.pie(
        values=vc.values,
        names=[n.title() for n in vc.index],
        color_discrete_sequence=["#3498db", "#2ecc71", "#e74c3c"],
        hole=0.45,
        title="Sentiment Distribution",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        margin=dict(t=40, b=0, l=0, r=0),
        legend=dict(font=dict(color="white")),
        title_font=dict(color="white"),
    )
    fig.update_traces(textinfo="percent+label", textfont_color="white")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Sample Headlines:**")
    sample = df.sample(4, random_state=42)[["sentiment", "text"]]
    for _, row in sample.iterrows():
        color = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}.get(row.sentiment, "#fff")
        badge = {"positive": "🟢", "negative": "🔴", "neutral": "🔵"}.get(row.sentiment, "⚪")
        text_short = row.text[:110] + "…" if len(row.text) > 110 else row.text
        st.markdown(
            f"""
            <div style='background:#111; border-left:3px solid {color};
                        padding:8px 12px; margin:4px 0; border-radius:4px; font-size:12px;'>
                {badge} <span style='color:{color}; font-weight:600;'>{row.sentiment.title()}</span>
                <br><span style='color:#ccc;'>{text_short}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ── Hypotheses ───────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("## 🔭 Research Hypotheses")
hyps = [
    ("H1", "Financial news sentiment significantly influences short-term stock market movements."),
    ("H2", "AI-driven analysis can effectively identify positive and negative market signals from news."),
    ("H3", "ML models trained on sentiment + historical data can predict stock price direction."),
    ("H4", "The BiLSTM + Attention model outperforms a Baseline LSTM on financial sentiment classification."),
    ("H5", "FinBERT (domain-specific transformer) outperforms VADER (rule-based) on financial text."),
]

cols = st.columns(len(hyps))
for col, (hid, text) in zip(cols, hyps):
    with col:
        st.markdown(
            f"""
            <div style='background:#1a1a2e; border:1px solid #1DB954; border-radius:8px;
                        padding:12px; text-align:center; height:140px;'>
                <b style='color:#1DB954; font-size:18px;'>{hid}</b><br>
                <span style='color:#ccc; font-size:12px;'>{text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#555; font-size:12px;'>FinSentAI Dashboard · Arpit Saxena · PGDM RBA 24-26 · Capstone Project 2026</p>",
    unsafe_allow_html=True,
)
