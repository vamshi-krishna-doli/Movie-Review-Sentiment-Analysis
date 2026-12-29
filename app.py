import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# Download NLTK data once (cached so it doesn't re-run on every click)
@st.cache_resource
def load_nltk_assets():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    
    stop_words = set(stopwords.words("english"))
    negations = {
        "not", "no", "never", "nor", "neither", 
        "none", "nothing", "nowhere", "hardly", "barely"
    }
    return stop_words - negations, WordNetLemmatizer()

@st.cache_resource
def load_model_and_vectorizer():
    model = joblib.load("best_model.joblib")
    vectorizer = joblib.load("vectorizer.joblib")
    return model, vectorizer

stop_words, lemmatizer = load_nltk_assets()
model, vectorizer = load_model_and_vectorizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)           # Remove HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text)  # Remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)        # Remove numbers & punctuation
    words = text.split()
    cleaned = [
        lemmatizer.lemmatize(w) for w in words
        if w not in stop_words and len(w) > 1
    ]
    return " ".join(cleaned)

# UI Layout
st.title("🎬 Movie Review Sentiment Analyzer")
st.write(
    "Paste any movie review below to predict whether it is **Positive** or **Negative** "
    "using your trained **TF-IDF + Logistic Regression** model (89.98% test accuracy)."
)

review_input = st.text_area(
    "Enter a movie review:",
    height=150,
    placeholder="e.g., An absolute masterpiece! The cinematography and acting were breathtaking."
)

if st.button("Analyze Sentiment", type="primary"):
    if not review_input.strip():
        st.warning("Please enter a movie review first.")
    else:
        cleaned = clean_text(review_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        probs = model.predict_proba(vec)[0]
        confidence = probs.max() * 100

        if pred == 1:
            st.success(f"**Positive** ({confidence:.2f}% confidence)")
        else:
            st.error(f"**Negative** ({confidence:.2f}% confidence)")

        st.progress(int(confidence))
        with st.expander("See cleaned text sent to the model"):
            st.write(cleaned if cleaned else "_(empty after cleaning)_")
