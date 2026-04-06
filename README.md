# 📈 FinSentAI — AI-Driven Financial News Sentiment Dashboard

**Capstone Project | Arpit Saxena | PGDM – Research and Business Analytics 24-26**  
**Faculty Guide:** Prof. Dr. P. V. Chandrika

---

## 🎯 Project Overview

An interactive Streamlit dashboard for the capstone project:  
**"AI-Driven Financial News Sentiment Analysis for Stock Market Movement Prediction"**

The dashboard covers:
- 📊 Dataset EDA and project overview (Home)
- 🧠 Baseline LSTM vs BiLSTM with Attention + GloVe embeddings comparison
- 💬 VADER vs FinBERT sentiment analysis comparison
- 🔮 Live prediction engine for any financial headline or file upload

---

## 🗂️ Repository Structure

```
dashboard/
├── Home.py                          # Main entry (Home page)
├── pages/
│   ├── 1_🧠_LSTM_vs_BiLSTM.py       # Page 1: Model comparison
│   ├── 2_💬_VADER_vs_FinBERT.py     # Page 2: Sentiment tools
│   └── 3_🔮_Live_Prediction.py      # Page 3: Live prediction
├── data/
│   └── all-data.csv                 # Financial PhraseBank dataset
├── .streamlit/
│   └── config.toml                  # Dark theme config
├── requirements.txt
└── README.md
```

---

## 🚀 Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the dashboard
streamlit run Home.py
```

Open `http://localhost:8501` in your browser.

---

## ☁️ Deploy to Streamlit Community Cloud (Free)

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Set:
   - **Repository:** `<your-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `Home.py`
5. Click **"Deploy"**

> ⚠️ Make sure `data/all-data.csv` is committed to the repo. The dashboard loads it on startup.

---

## 📦 Dataset

**Financial PhraseBank** (Malo et al., 2014)  
- 4,846 financial news headlines
- Labels: Positive / Negative / Neutral
- Source: [Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)

Place the dataset at: `data/all-data.csv` (columns: `sentiment`, `text`, no header)

---

## 🔑 Key Results

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Baseline LSTM | 79.2% | 0.76 |
| BiLSTM + Attention + GloVe | **85.5%** | **0.84** |
| VADER (Rule-Based) | 68.2% | 0.62 |
| FinBERT (Transformer) | **87.4%** | **0.84** |

---

## 📜 License

Academic use only — Capstone Project 2026.
