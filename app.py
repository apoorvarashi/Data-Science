import streamlit as st
import joblib
import nltk
import re
import string
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -----------------------------------------
# 1. Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="Twitter Sentiment Tracker",
    layout="centered",
    page_icon="💬"
)

# -----------------------------------------
# 2. Custom Background + Styling
# -----------------------------------------
st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(to bottom right, #f3f3f3, #e9eef5);
        }
        .title-style {
            font-size: 36px;
            font-weight: bold;
            color: #2b2b2b;
            text-align: center;
        }
        .subtitle-style {
            font-size: 18px;
            color: #555;
            text-align: center;
            margin-bottom: 20px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='title-style'>💬 Twitter Sentiment Tracker</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-style'>Understand emotions behind every tweet</p>", unsafe_allow_html=True)

# -----------------------------------------
# 3. Load Model & Vectorizer
# -----------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_artifacts()
except:
    st.error("❌ Model or vectorizer not found! Make sure 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' exist.")
    st.stop()

# -----------------------------------------
# 4. NLTK Resources
# -----------------------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# -----------------------------------------
# 5. Cleaning Function
# -----------------------------------------
def clean_tweet(text):
    text = str(text).lower()

    text = contractions.fix(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")

    text = emoji.replace_emoji(text, replace='')
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = nltk.word_tokenize(text)
    cleaned = [
        lemmatizer.lemmatize(w) 
        for w in tokens 
        if w not in stop_words and len(w) > 2
    ]

    return " ".join(cleaned)

# -----------------------------------------
# 6. Prediction Function
# -----------------------------------------
def predict_sentiment(tweet):
    cleaned = clean_tweet(tweet)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    return prediction, cleaned

# -----------------------------------------
# 7. Input Section
# -----------------------------------------
st.subheader("🔍 Enter a Tweet to Analyze")
tweet_text = st.text_area("Type or paste a tweet...", height=140)

if st.button("Analyze Sentiment"):
    if not tweet_text.strip():
        st.warning("⚠️ Please enter a tweet first.")
    else:
        sentiment, cleaned = predict_sentiment(tweet_text)

        # Show sentiment result
        if sentiment.lower() == "positive":
            st.success("😊 Positive Sentiment Detected!")
        elif sentiment.lower() == "negative":
            st.error("😠 Negative Sentiment Detected!")
        else:
            st.info("😐 Neutral Sentiment Detected!")

        # Show cleaned text
        st.write(" 🧹 Cleaned Tweet Used by the Model:")
        st.code(cleaned)

# -----------------------------------------
# 8. Model Info Section
# -----------------------------------------
st.write("---")


st.write("Developed by Apoorva Bhadauria ❤️")
