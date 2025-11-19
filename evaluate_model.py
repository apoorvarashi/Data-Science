import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from wordcloud import WordCloud

# -------------------------------------------
# 1. LOAD MODEL & VECTORIZER
# -------------------------------------------
print("\n📥 Loading model and vectorizer...")

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# -------------------------------------------
# 2. LOAD DATASET (Your Dataset)
# -------------------------------------------
print("\n📄 Loading dataset...")

df = pd.read_csv("test.csv", encoding="latin-1")
df = df[['text', 'sentiment']].dropna()
X = df["text"]
y = df["sentiment"]

# -------------------------------------------
# 3. PREPROCESS TEXT (same cleaning as training)
# -------------------------------------------
import nltk, re, string, contractions, emoji
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_tweet(text):
    text = str(text).lower()
    text = contractions.fix(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = emoji.replace_emoji(text, replace='')

    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = nltk.word_tokenize(text)
    cleaned = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok not in stop_words and len(tok) > 2
    ]
    return " ".join(cleaned)

df["clean_text"] = df["text"].apply(clean_tweet)

X_clean = vectorizer.transform(df["clean_text"])

# -------------------------------------------
# 4. PREDICT
# -------------------------------------------
print("\n🤖 Predicting...")
preds = model.predict(X_clean)

# -------------------------------------------
# 5. ACCURACY & CLASSIFICATION REPORT
# -------------------------------------------
print("\n🎯 Accuracy:", accuracy_score(y, preds))
print("\n📄 Classification Report:\n")
print(classification_report(y, preds))

# -------------------------------------------
# 6. CONFUSION MATRIX
# -------------------------------------------
cm = confusion_matrix(y, preds)
labels = sorted(df["sentiment"].unique())

plt.figure(figsize=(7,6))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()

# -------------------------------------------
# 7. PIE CHART (Sentiment Distribution)
# -------------------------------------------
plt.figure(figsize=(6,6))
df["sentiment"].value_counts().plot.pie(autopct="%1.1f%%", shadow=True)
plt.title("Sentiment Distribution in Dataset")
plt.ylabel("")
plt.savefig("sentiment_distribution.png")
plt.show()

# -------------------------------------------
# 8. WORDCLOUDS FOR EACH SENTIMENT
# -------------------------------------------
sentiments = df["sentiment"].unique()

for sentiment in sentiments:
    text = " ".join(df[df["sentiment"]==sentiment]["clean_text"])
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)

    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"WordCloud - {sentiment.upper()}")
    plt.savefig(f"wordcloud_{sentiment}.png")
    plt.show()

# -------------------------------------------
# 9. ROC CURVE (One-vs-Rest)
# -------------------------------------------
print("\n📊 Generating ROC Curve...")

y_bin = label_binarize(y, classes=labels)
preds_bin = label_binarize(preds, classes=labels)

plt.figure(figsize=(8,6))

for i, sentiment in enumerate(labels):
    fpr, tpr, _ = roc_curve(y_bin[:, i], preds_bin[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{sentiment} (AUC={roc_auc:.2f})")

plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Multi-class")
plt.legend()
plt.savefig("roc_curve.png")
plt.show()

# -------------------------------------------
# 10. PRECISION-RECALL CURVE
# -------------------------------------------
print("\n📊 Generating Precision–Recall Curve...")

plt.figure(figsize=(8,6))

for i, sentiment in enumerate(labels):
    precision, recall, _ = precision_recall_curve(y_bin[:, i], preds_bin[:, i])
    plt.plot(recall, precision, label=f"{sentiment}")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve")
plt.legend()
plt.savefig("precision_recall_curve.png")
plt.show()

print("\n✅ All evaluation graphs saved successfully!")
