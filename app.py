import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
from nltk.corpus import stopwords

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Product Review Sentiment Analysis", page_icon="📊", layout="wide")

DATA_PATH = "data/flipkart_reviews_vader_labeled.csv"
COMPARISON_PATH = "outputs/powerbi_model_comparison.csv"
MODEL_PATH = "outputs/models/svm_model.pkl"
VECTORIZER_PATH = "outputs/models/tfidf_vectorizer.pkl"

# =========================================================
# LOADERS (cached)
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['Sentiment'] = df['Sentiment'].str.lower()
    return df

@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_vectorizer():
    return joblib.load(VECTORIZER_PATH)

# Same cleaning logic used during training — MUST match preprocess.py
stop_words = set(stopwords.words("english"))
negation_words = {"not", "no", "nor", "never", "don't", "didn't", "won't", "doesn't", "isn't", "wasn't", "aren't"}
stop_words = stop_words - negation_words

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(words)

df = load_data()
comparison = load_comparison()
svm_model = load_model()
tfidf = load_vectorizer()

# =========================================================
# HEADER
# =========================================================
st.title("📊 Product Review Sentiment Analysis")
st.caption("VADER Lexicon-Based Labeling + TF-IDF + Machine Learning | Dataset: Flipkart Product Reviews (Kaggle)")
st.divider()

# =========================================================
# SIDEBAR FILTERS
# =========================================================
st.sidebar.header("🔎 Filters")
sentiment_filter = st.sidebar.multiselect(
    "Filter by VADER Sentiment",
    options=sorted(df["VADER_Sentiment"].unique()),
    default=sorted(df["VADER_Sentiment"].unique())
)
min_r, max_r = int(df["Rate"].min()), int(df["Rate"].max())
rating_filter = st.sidebar.slider("Filter by Rating", min_r, max_r, (min_r, max_r))

fdf = df[df["VADER_Sentiment"].isin(sentiment_filter) & df["Rate"].between(*rating_filter)]

# =========================================================
# SECTION 1 — DATASET OVERVIEW
# =========================================================
st.subheader("📁 Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Reviews", f"{len(fdf):,}")
c2.metric("Unique Products", f"{fdf['product_name'].nunique():,}")
c3.metric("Avg Rating", f"{fdf['Rate'].mean():.2f} ⭐")
c4.metric("Avg Review Length", f"{fdf['Review'].astype(str).apply(lambda x: len(x.split())).mean():.1f} words")

st.divider()

# =========================================================
# SECTION 2 — SENTIMENT DISTRIBUTION (VADER vs Original)
# =========================================================
st.subheader("📈 Sentiment Distribution")
col1, col2 = st.columns(2)

with col1:
    vc = fdf["VADER_Sentiment"].value_counts().reset_index()
    vc.columns = ["Sentiment", "Count"]
    fig1 = px.pie(vc, names="Sentiment", values="Count", hole=0.45,
                  title="VADER-Generated Sentiment",
                  color="Sentiment",
                  color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    oc = fdf["Sentiment"].value_counts().reset_index()
    oc.columns = ["Sentiment", "Count"]
    fig2 = px.pie(oc, names="Sentiment", values="Count", hole=0.45,
                  title="Original Dataset Sentiment",
                  color="Sentiment",
                  color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
    st.plotly_chart(fig2, use_container_width=True)

agreement = (fdf["VADER_Sentiment"] == fdf["Sentiment"]).mean()
st.info(f"🔍 VADER labels agree with the original dataset labels only **{agreement*100:.2f}%** of the time — highlighting the gap between lexicon-based and rating-derived sentiment.")

# Rating vs sentiment
rs = fdf.groupby(["Rate", "VADER_Sentiment"]).size().reset_index(name="Count")
fig3 = px.bar(rs, x="Rate", y="Count", color="VADER_Sentiment", barmode="group",
              title="Star Rating vs VADER Sentiment",
              color_discrete_map={"positive": "green", "negative": "red", "neutral": "gray"})
st.plotly_chart(fig3, use_container_width=True)

st.divider()

# =========================================================
# SECTION 3 — WORD CLOUDS
# =========================================================
st.subheader("☁️ Word Clouds by Sentiment")
wc_col1, wc_col2 = st.columns(2)

def make_wordcloud(text, colormap):
    wc = WordCloud(width=800, height=400, background_color="white", colormap=colormap).generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig

with wc_col1:
    pos_text = " ".join(fdf[fdf["VADER_Sentiment"] == "positive"]["Cleaned_Review"].dropna().astype(str))
    if pos_text.strip():
        st.pyplot(make_wordcloud(pos_text, "Greens"), use_container_width=True)
        st.caption("Positive Reviews")

with wc_col2:
    neg_text = " ".join(fdf[fdf["VADER_Sentiment"] == "negative"]["Cleaned_Review"].dropna().astype(str))
    if neg_text.strip():
        st.pyplot(make_wordcloud(neg_text, "Reds"), use_container_width=True)
        st.caption("Negative Reviews")

st.divider()

# =========================================================
# SECTION 4 — MODEL PERFORMANCE COMPARISON (the key insight)
# =========================================================
st.subheader("🏆 Model Performance: VADER Labels vs Original Labels")

fig4 = px.bar(
    comparison, x="Model", y="Accuracy", color="Target_Type", barmode="group",
    title="Accuracy Comparison — Why 98% Isn't the Full Story",
    text_auto=".2%",
    color_discrete_map={"VADER Labels": "#4C9AFF", "Original Labels": "#FF8C42"}
)
fig4.update_layout(yaxis_range=[0, 1.1])
st.plotly_chart(fig4, use_container_width=True)

st.warning(
    "⚠️ **Why the gap?** Models trained to predict VADER labels hit ~98% accuracy because VADER's own "
    "lexicon rules and the TF-IDF features rely on the same sentiment words — the model is essentially "
    "re-learning VADER's rule, not judging sentiment independently. Accuracy drops to ~69% when tested "
    "against the original (rating-derived) labels — a more realistic measure of real-world performance."
)

st.dataframe(comparison, use_container_width=True)

st.divider()

# =========================================================
# SECTION 5 — LIVE PREDICTION
# =========================================================
st.subheader("🔍 Try It: Live Sentiment Prediction")
st.write("Enter a review — it will be cleaned the same way training data was, then classified by the SVM model.")

review_input = st.text_area("Your review:", placeholder="e.g. Product quality is bad, not worth the money")

if st.button("🚀 Predict Sentiment"):
    if review_input.strip():
        cleaned = clean_text(review_input)
        vec = tfidf.transform([cleaned])
        pred = svm_model.predict(vec)[0]
        emoji = {"positive": "😊", "negative": "😞", "neutral": "😐"}.get(pred, "")
        st.success(f"Predicted Sentiment: **{pred.upper()}** {emoji}")
        st.caption(f"Cleaned text used for prediction: `{cleaned}`")
    else:
        st.warning("Please enter a review first.")

st.divider()

# =========================================================
# SECTION 6 — RAW DATA
# =========================================================
st.subheader("📋 Review Data Explorer")
cols = ["product_name", "Rate", "Review", "Sentiment", "VADER_Sentiment", "VADER_Compound"]
cols = [c for c in cols if c in fdf.columns]
st.dataframe(fdf[cols].head(200), use_container_width=True)

st.divider()

# =========================================================
# SECTION 7 — CONCLUSION
# =========================================================
st.subheader("📝 Conclusion")
st.markdown("""
**Key Findings**
- VADER agreed with the original dataset's sentiment labels only 54.31% of the time.
- Models predicting VADER labels scored ~98% accuracy, but the same models scored only ~69% predicting original labels — revealing that the high score reflected label-feature overlap, not true model skill.
- The neutral class was the hardest to classify across every experiment.

**Challenges Faced**
- Very short reviews (avg ~2 words) limited the contextual signal available to models.
- Diagnosing and validating the accuracy inflation required a dedicated second experiment.

**Future Scope**
- Apply transformer-based models (BERT, RoBERTa) for deeper contextual understanding.
- Use manually annotated labels instead of relying solely on lexicon or rating-derived sentiment.
- Extend to aspect-based sentiment analysis (e.g., sentiment about price vs. quality separately).

**Applications**
- Automated customer feedback triage for e-commerce sellers.
- Product quality monitoring from aggregated review sentiment trends.
- Early detection of negative sentiment spikes for customer service escalation.
""")

st.divider()
st.caption("Product Review Sentiment Analysis Dashboard | VADER + TF-IDF + ML | Built with Streamlit")