import pandas as pd
import numpy as np
import re
import string
import joblib
import nltk
import contractions

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV

# -----------------------------
# NLTK Downloads
# -----------------------------
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# -----------------------------
# 1. Load Your Dataset
# -----------------------------
df = pd.read_csv("test.csv", encoding="latin-1")

# Keep only required columns
df = df[['text', 'sentiment']].dropna()

# -----------------------------
# 2. Cleaning Function
# -----------------------------
def clean_tweet(text):
    text = str(text).lower()

    text = contractions.fix(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")

    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = nltk.word_tokenize(text)
    cleaned = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(cleaned)

df["clean_text"] = df["text"].apply(clean_tweet)

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4. TF-IDF Vectorizer
# -----------------------------
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,2),
    sublinear_tf=True,
    min_df=2
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 5. Optimized SVM (LinearSVC)
# -----------------------------
param_grid = {"C": [0.5, 1, 2]}

grid = GridSearchCV(
    LinearSVC(class_weight='balanced'),
    param_grid,
    scoring='f1_macro',
    cv=3,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train_vec, y_train)
best_model = grid.best_estimator_

print("\n🔥 Best Parameters:", grid.best_params_)

# -----------------------------
# 6. Evaluate Model
# -----------------------------
preds = best_model.predict(X_test_vec)

print("\n🎯 Accuracy:", accuracy_score(y_test, preds))
print("\n📄 Classification Report:\n", classification_report(y_test, preds))

# -----------------------------
# 7. Save Model
# -----------------------------
joblib.dump(best_model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\n💾 Model saved successfully!")
