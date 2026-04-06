import streamlit as st
import pandas as pd
import numpy as np
import re
import io
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Live Prediction", page_icon="🔮", layout="wide")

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
        📌 <b><a href='/' style='color:#ccc;'>Home</a></b> — Project Overview<br>
        🧠 <b><a href='/LSTM_vs_BiLSTM' style='color:#ccc;'>LSTM vs BiLSTM</a></b> — Model Comparison<br>
        💬 <b><a href='/VADER_vs_FinBERT' style='color:#ccc;'>VADER vs FinBERT</a></b> — Sentiment Tools<br>
        🔮 <b>Live Prediction</b> — Try It Yourself ✅
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='border-color:#333;'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:12px; color:#888; text-align:center;'><b>Student:</b> Arpit Saxena<br><b>Program:</b> PGDM – RBA 24-26<br><b>Guide:</b> Prof. Dr. P. V. Chandrika</div>",
        unsafe_allow_html=True,
    )

# ── VADER-based prediction engine (pure Python, no external models needed) ───

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader_available = True
    analyzer = SentimentIntensityAnalyzer()
except ImportError:
    vader_available = False

# Financial keyword sets (from financial_sentiment_analysis.ipynb)
POSITIVE_WORDS = {
    'profit', 'growth', 'increase', 'rise', 'gain', 'record', 'surge', 'beat',
    'strong', 'positive', 'improve', 'expand', 'boost', 'rally', 'recovery',
    'revenue', 'earnings', 'dividend', 'acquisition', 'partnership', 'upgrade',
    'outperform', 'exceed', 'target', 'opportunity', 'milestone', 'higher',
    'raised', 'elevated', 'upbeat', 'optimistic', 'robust', 'momentum',
}
NEGATIVE_WORDS = {
    'loss', 'decline', 'drop', 'fall', 'cut', 'layoff', 'bankruptcy', 'warning',
    'weak', 'negative', 'debt', 'miss', 'reduce', 'concern', 'risk', 'deficit',
    'downgrade', 'lawsuit', 'investigation', 'fraud', 'default', 'lower',
    'decrease', 'pressure', 'headwind', 'disappointing', 'challenges', 'volatile',
    'uncertainty', 'slowdown', 'contraction', 'impairment', 'writeoff',
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_vader_scores(text):
    if vader_available:
        return analyzer.polarity_scores(text)
    # Fallback if VADER not installed
    cleaned = preprocess_text(text)
    words = set(cleaned.split())
    pos = len(words & POSITIVE_WORDS)
    neg = len(words & NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        compound = 0.0
    else:
        compound = (pos - neg) / (pos + neg + 1)
    return {"pos": pos/(total+1), "neg": neg/(total+1), "neu": 0.5, "compound": compound}

def vader_label_from_compound(compound):
    if compound >= 0.05:
        return "positive", "#2ecc71", "🟢", "Bullish 📈"
    elif compound <= -0.05:
        return "negative", "#e74c3c", "🔴", "Bearish 📉"
    else:
        return "neutral", "#3498db", "🔵", "Neutral ➡️"

def count_keywords(text, word_set):
    words = set(preprocess_text(text).split())
    return len(words & word_set)

def finbert_heuristic(text):
    """
    Rule-based FinBERT approximation using financial keywords.
    Simulates FinBERT behaviour without needing GPU/downloads.
    """
    cleaned = preprocess_text(text)
    words = cleaned.split()
    word_set = set(words)

    pos_score = 0.0
    neg_score = 0.0

    # Keyword matching with weights
    for w in words:
        if w in POSITIVE_WORDS:
            pos_score += 1.0
        if w in NEGATIVE_WORDS:
            neg_score += 1.0

    # Phrase-level boosts
    low = text.lower()
    if "profit warning" in low or "warns of" in low or "issues warning" in low:
        neg_score += 2.5
    if "beat expectations" in low or "above forecast" in low:
        pos_score += 2.0
    if "declared dividend" in low or "raised dividend" in low:
        pos_score += 2.0
    if "filed for bankruptcy" in low or "files for bankruptcy" in low:
        neg_score += 3.0
    if "remained flat" in low or "unchanged" in low:
        neg_score += 0.5
        pos_score += 0.5
    if "record high" in low or "all-time high" in low:
        pos_score += 2.0
    if "fell short" in low or "missed forecast" in low:
        neg_score += 2.0

    total = pos_score + neg_score + 1e-9
    pos_p = pos_score / total
    neg_p = neg_score / total
    neu_p = max(0, 1 - pos_p - neg_p)

    # Normalize
    s = pos_p + neg_p + neu_p
    pos_p /= s
    neg_p /= s
    neu_p /= s

    if pos_p > neg_p and pos_p > neu_p:
        return "positive", "#2ecc71", round(pos_p, 3), "Bullish 📈"
    elif neg_p > pos_p and neg_p > neu_p:
        return "negative", "#e74c3c", round(neg_p, 3), "Bearish 📉"
    else:
        return "neutral", "#3498db", round(neu_p, 3), "Neutral ➡️"

def analyze_headline(text):
    vader_scores = get_vader_scores(text)
    v_label, v_color, v_emoji, v_signal = vader_label_from_compound(vader_scores["compound"])
    fb_label, fb_color, fb_conf, fb_signal = finbert_heuristic(text)
    pos_kw = count_keywords(text, POSITIVE_WORDS)
    neg_kw = count_keywords(text, NEGATIVE_WORDS)

    # Ensemble: agree=high confidence, disagree=use FinBERT
    if v_label == fb_label:
        final_label = fb_label
        final_conf  = min(0.95, fb_conf + 0.1)
        agree = True
    else:
        final_label = fb_label  # FinBERT wins when disagreement
        final_conf  = fb_conf
        agree = False

    signal_map = {"positive": "Bullish 📈", "negative": "Bearish 📉", "neutral": "Neutral ➡️"}
    color_map  = {"positive": "#2ecc71",    "negative": "#e74c3c",    "neutral": "#3498db"}

    return {
        "text": text,
        "vader_label": v_label,
        "vader_compound": round(vader_scores["compound"], 4),
        "vader_pos": round(vader_scores["pos"], 3),
        "vader_neg": round(vader_scores["neg"], 3),
        "vader_neu": round(vader_scores["neu"], 3),
        "finbert_label": fb_label,
        "finbert_confidence": fb_conf,
        "final_label": final_label,
        "final_color": color_map[final_label],
        "final_signal": signal_map[final_label],
        "final_confidence": final_conf,
        "models_agree": agree,
        "pos_keywords": pos_kw,
        "neg_keywords": neg_kw,
    }

def parse_uploaded_file(file) -> list[str]:
    """Parse .txt or .csv into a list of headlines."""
    headlines = []
    if file.name.endswith(".csv"):
        df = pd.read_csv(file, encoding="latin-1")
        # Try to find text column
        text_col = None
        for col in df.columns:
            if col.lower() in ["text", "headline", "news", "title", "sentence"]:
                text_col = col
                break
        if text_col is None:
            text_col = df.columns[0]
        headlines = df[text_col].dropna().astype(str).tolist()
    else:
        content = file.read().decode("latin-1")
        for line in content.split("\n"):
            line = line.strip()
            # Remove @label suffix (as in the dataset file)
            if "@" in line:
                line = line.rsplit("@", 1)[0].strip()
            if line:
                headlines.append(line)
    return headlines

# ── Page Header ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <h1 style='color:#1DB954;'>🔮 Live Financial Sentiment Prediction</h1>
    <p style='color:#aaa;'>Analyze financial headlines using VADER + FinBERT-style inference engine</p>
    <hr>
    """,
    unsafe_allow_html=True,
)

# ── Input Tabs ────────────────────────────────────────────────────────────────
tab_single, tab_bulk = st.tabs(["✏️ Single Headline", "📂 Upload File (Bulk)"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: Single Headline
# ══════════════════════════════════════════════════════════════════════════════
with tab_single:
    st.markdown("### 🔍 Analyze a Single Headline")

    example_headlines = [
        "Select an example or type your own...",
        "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in 2007 representing 7.7% of net sales.",
        "The company issued a profit warning and expects full-year losses to exceed estimates.",
        "Net sales increased by 5.2% to EUR 205.5 mn, and operating profit by 34.9%.",
        "The firm filed for bankruptcy protection after failing to service its debt obligations.",
        "Helsinki shares closed higher, led by Nokia after plans to team up with Sanyo.",
        "Revenue declined 8% year-on-year due to challenging macro environment.",
        "The board declared an interim dividend of 0.15 EUR per share, beating analyst expectations.",
    ]

    selected = st.selectbox("💡 Try an example headline:", example_headlines)

    default_text = "" if selected == example_headlines[0] else selected
    headline_input = st.text_area(
        "Or type / paste your own financial headline:",
        value=default_text,
        height=80,
        placeholder="e.g. The company reported record quarterly earnings, beating analyst estimates by 12%.",
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        analyze_btn = st.button("🚀 Analyze", type="primary", use_container_width=True)

    if analyze_btn and headline_input.strip():
        result = analyze_headline(headline_input.strip())

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📊 Analysis Results")

        # ── Headline display ──
        st.markdown(
            f"""
            <div style='background:#111; border-left:4px solid {result["final_color"]};
                        padding:12px 16px; border-radius:6px; margin-bottom:16px;'>
            <b style='color:#aaa; font-size:12px;'>HEADLINE:</b><br>
            <span style='color:#fff; font-size:15px;'>"{result["text"]}"</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Main verdict ──
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                f"""
                <div style='background:#1a1a2e; border:2px solid {result["final_color"]};
                            border-radius:10px; padding:20px; text-align:center;'>
                <div style='font-size:13px; color:#aaa;'>🏅 FINAL VERDICT</div>
                <div style='font-size:36px; font-weight:900; color:{result["final_color"]};'>
                    {result["final_label"].upper()}
                </div>
                <div style='font-size:16px; color:{result["final_color"]};'>{result["final_signal"]}</div>
                <div style='font-size:12px; color:#aaa; margin-top:8px;'>
                Confidence: {result["final_confidence"]*100:.1f}%
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            v_color = "#2ecc71" if result["vader_label"] == "positive" else "#e74c3c" if result["vader_label"] == "negative" else "#3498db"
            st.markdown(
                f"""
                <div style='background:#1a1a2e; border:1px solid #f39c12; border-radius:10px;
                            padding:16px; text-align:center;'>
                <div style='font-size:13px; color:#f39c12;'>📖 VADER</div>
                <div style='font-size:28px; font-weight:700; color:{v_color};'>
                    {result["vader_label"].upper()}
                </div>
                <div style='font-size:12px; color:#aaa; margin-top:8px;'>
                Compound: {result["vader_compound"]}<br>
                Pos: {result["vader_pos"]} | Neg: {result["vader_neg"]} | Neu: {result["vader_neu"]}
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            fb_color = "#2ecc71" if result["finbert_label"] == "positive" else "#e74c3c" if result["finbert_label"] == "negative" else "#3498db"
            agree_badge = "✅ Agree" if result["models_agree"] else "⚠️ Disagree"
            agree_color = "#1DB954" if result["models_agree"] else "#f39c12"
            st.markdown(
                f"""
                <div style='background:#1a1a2e; border:1px solid #1DB954; border-radius:10px;
                            padding:16px; text-align:center;'>
                <div style='font-size:13px; color:#1DB954;'>🤖 FinBERT-style</div>
                <div style='font-size:28px; font-weight:700; color:{fb_color};'>
                    {result["finbert_label"].upper()}
                </div>
                <div style='font-size:12px; color:#aaa; margin-top:8px;'>
                Confidence: {result["finbert_confidence"]*100:.1f}%<br>
                Pos Keywords: {result["pos_keywords"]} | Neg Keywords: {result["neg_keywords"]}<br>
                <span style='color:{agree_color};'>{agree_badge}</span>
                </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── VADER Score Gauge ──
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 📐 VADER Score Breakdown")

        col_gauge, col_bar = st.columns([1, 1.5])

        with col_gauge:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=result["vader_compound"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "VADER Compound Score", "font": {"color": "white", "size": 13}},
                gauge={
                    "axis": {"range": [-1, 1], "tickcolor": "white"},
                    "bar": {"color": result["final_color"]},
                    "bgcolor": "#1a1a2e",
                    "steps": [
                        {"range": [-1, -0.05], "color": "#2a0a0a"},
                        {"range": [-0.05, 0.05], "color": "#0a0a2a"},
                        {"range": [0.05, 1],   "color": "#0a2a0a"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 2},
                        "thickness": 0.75,
                        "value": result["vader_compound"],
                    },
                },
                number={"font": {"color": result["final_color"], "size": 28}},
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white", height=230, margin=dict(t=0, b=0),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_bar:
            fig_scores = go.Figure([
                go.Bar(
                    x=["Positive", "Negative", "Neutral"],
                    y=[result["vader_pos"], result["vader_neg"], result["vader_neu"]],
                    marker_color=["#2ecc71", "#e74c3c", "#3498db"],
                    text=[f"{v:.3f}" for v in [result["vader_pos"], result["vader_neg"], result["vader_neu"]]],
                    textposition="outside",
                    textfont=dict(color="white"),
                )
            ])
            fig_scores.update_layout(
                title="VADER Component Scores",
                yaxis=dict(range=[0, 1.1], gridcolor="#333"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,20,30,1)",
                font_color="white", height=230, margin=dict(t=40, b=0),
            )
            st.plotly_chart(fig_scores, use_container_width=True)

    elif analyze_btn:
        st.warning("⚠️ Please enter a headline to analyze.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: Bulk Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab_bulk:
    st.markdown("### 📂 Bulk Headline Analysis")
    st.markdown(
        """
        Upload a file with financial headlines. Supported formats:
        - **`.txt`** — one headline per line (labels like `@positive` are auto-stripped)
        - **`.csv`** — must have a column named `text`, `headline`, `news`, or `title`
        """
    )

    uploaded = st.file_uploader(
        "Upload your headlines file",
        type=["txt", "csv"],
        help="Upload the data_for_prediction_sheet.txt or any CSV with headlines",
    )

    max_rows = st.slider("Max headlines to analyze:", 10, 500, 100, step=10)

    if uploaded:
        with st.spinner("Parsing file..."):
            headlines = parse_uploaded_file(uploaded)
            headlines = [h for h in headlines if len(h.strip()) > 10][:max_rows]

        st.success(f"✅ Loaded **{len(headlines):,}** headlines. Running analysis...")

        with st.spinner("Analyzing sentiment..."):
            results = [analyze_headline(h) for h in headlines]
            df_results = pd.DataFrame(results)

        st.markdown("---")
        st.markdown("### 📊 Batch Analysis Results")

        # ── Summary Metrics ──
        vc = df_results["final_label"].value_counts()
        total = len(df_results)

        m1, m2, m3, m4 = st.columns(4)
        for metric_col, label, emoji, color in [
            (m1, "positive", "🟢", "#2ecc71"),
            (m2, "negative", "🔴", "#e74c3c"),
            (m3, "neutral",  "🔵", "#3498db"),
            (m4, None,       "🤝", "#1DB954"),
        ]:
            with metric_col:
                if label:
                    count = vc.get(label, 0)
                    pct   = count / total * 100
                    st.markdown(
                        f"""
                        <div style='background:#1a1a2e; border:1px solid {color};
                                    border-radius:8px; padding:12px; text-align:center;'>
                        <div style='font-size:22px;'>{emoji}</div>
                        <div style='font-size:24px; font-weight:700; color:{color};'>{count}</div>
                        <div style='font-size:11px; color:#aaa;'>{label.title()} ({pct:.1f}%)</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    agree_rate = df_results["models_agree"].mean() * 100
                    st.markdown(
                        f"""
                        <div style='background:#1a1a2e; border:1px solid {color};
                                    border-radius:8px; padding:12px; text-align:center;'>
                        <div style='font-size:22px;'>{emoji}</div>
                        <div style='font-size:24px; font-weight:700; color:{color};'>{agree_rate:.1f}%</div>
                        <div style='font-size:11px; color:#aaa;'>Model Agreement</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Charts ──
        col1, col2 = st.columns(2)

        with col1:
            label_vc = df_results["final_label"].value_counts()
            fig_pie = px.pie(
                values=label_vc.values,
                names=[n.title() for n in label_vc.index],
                color_discrete_sequence=["#2ecc71", "#e74c3c", "#3498db"],
                hole=0.42,
                title="Sentiment Distribution",
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font_color="white",
                margin=dict(t=40, b=0), height=320,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            fig_scatter = go.Figure([
                go.Scatter(
                    x=df_results.index,
                    y=df_results["vader_compound"],
                    mode="markers",
                    marker=dict(
                        color=df_results["final_label"].map(
                            {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
                        ),
                        size=6,
                        opacity=0.7,
                    ),
                    text=df_results["text"].str[:60],
                    hovertemplate="%{text}<br>Compound: %{y:.3f}<extra></extra>",
                )
            ])
            fig_scatter.add_hline(y=0.05, line_dash="dot", line_color="white", opacity=0.4)
            fig_scatter.add_hline(y=-0.05, line_dash="dot", line_color="white", opacity=0.4)
            fig_scatter.update_layout(
                title="VADER Compound Scores (All Headlines)",
                xaxis_title="Headline Index",
                yaxis_title="Compound Score",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,20,30,1)",
                font_color="white", height=320,
                yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        # ── Sentiment Timeline ──
        fig_hist = go.Figure([
            go.Histogram(
                x=df_results["vader_compound"],
                nbinsx=30,
                marker_color=df_results["final_label"].map(
                    {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#3498db"}
                )[0],
                marker=dict(
                    color=["#2ecc71" if v > 0.05 else "#e74c3c" if v < -0.05 else "#3498db"
                           for v in df_results["vader_compound"]],
                    line=dict(color="rgba(0,0,0,0)"),
                ),
                name="Headlines",
            )
        ])
        fig_hist.update_layout(
            title="VADER Compound Score Distribution Across All Headlines",
            xaxis_title="Compound Score",
            yaxis_title="Count",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,20,30,1)",
            font_color="white", height=280,
            yaxis=dict(gridcolor="#333"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # ── Full Results Table ──
        st.markdown("### 📄 Detailed Results Table")

        df_display = df_results[[
            "text", "final_label", "final_signal", "vader_compound",
            "vader_label", "finbert_label", "finbert_confidence", "models_agree",
        ]].copy()
        df_display.columns = [
            "Headline", "Predicted Label", "Market Signal", "VADER Compound",
            "VADER Label", "FinBERT Label", "FinBERT Confidence", "Models Agree",
        ]
        df_display["Headline"] = df_display["Headline"].str[:80] + "…"

        # Color rows
        def row_color(row):
            color_map = {"positive": "#0a2a0a", "negative": "#2a0a0a", "neutral": "#0a0a2a"}
            color = color_map.get(row["Predicted Label"], "")
            return [f"background-color:{color}"] * len(row)

        styled_df = df_display.style.apply(row_color, axis=1)
        st.dataframe(styled_df, use_container_width=True, height=400)

        # ── CSV Download ──
        csv_buffer = io.StringIO()
        df_results.to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇️ Download Full Results as CSV",
            data=csv_buffer.getvalue(),
            file_name="sentiment_predictions.csv",
            mime="text/csv",
        )

        # ── Model Agreement Breakdown ──
        st.markdown("### 🤝 Model Agreement Breakdown")

        agree_df = df_results.groupby(["vader_label", "finbert_label"]).size().reset_index(name="count")
        fig_agree = px.treemap(
            agree_df,
            path=["vader_label", "finbert_label"],
            values="count",
            color="count",
            color_continuous_scale="Greens",
            title="VADER vs FinBERT Label Agreement Treemap",
        )
        fig_agree.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="white",
            margin=dict(t=40, b=0), height=320,
        )
        st.plotly_chart(fig_agree, use_container_width=True)

    else:
        st.markdown(
            """
            <div style='background:#1a1a2e; border:2px dashed #555; border-radius:10px;
                        padding:40px; text-align:center; color:#888;'>
            <div style='font-size:40px;'>📁</div>
            <div style='font-size:16px; margin-top:8px;'>Upload a .txt or .csv file to analyze</div>
            <div style='font-size:13px; margin-top:4px;'>
            Try uploading <code>data_for_prediction_sheet.txt</code> from the dataset
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ── Footer Note ──────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.info(
    "ℹ️ **Note:** The FinBERT-style predictions on this page use a financial keyword-based heuristic "
    "engine for demo purposes (avoids downloading the 400MB model on each run). "
    "For full FinBERT inference, run `financial_sentiment_analysis.ipynb` in Colab with GPU support."
)
