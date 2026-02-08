import pandas as pd
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

nltk.download("stopwords")

# Load original dataset
df = pd.read_csv("../data/spam.csv", encoding="latin-1")
df = df.iloc[:, :2]
df.columns = ["label", "message"]
df["label"] = df["label"].str.lower().map({"ham": 0, "spam": 1})
df.dropna(inplace=True)

# 🔥 ADD MODERN PHISHING EXAMPLES (CRITICAL FIX)
modern_spam = [
    "Congratulations! You have won ₹50,000. Click this link now.",
    "You are eligible for a refund related to your recent transaction. Please confirm your information.",
    "Your PAN information requires immediate verification. Failure to update may result in penalties.",
    "Urgent: Your account will be suspended. Verify your details immediately.",
    "Claim your reward now. Limited time offer."
]

modern_df = pd.DataFrame({
    "label": [1] * len(modern_spam),
    "message": modern_spam
})

df = pd.concat([df, modern_df], ignore_index=True)

# NLP tools
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9₹$£\s]", " ", text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

df["message"] = df["message"].apply(clean_text)

X = df["message"]
y = df["label"]

# TF-IDF + bigrams (best for this dataset)
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True
)

X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

model = LinearSVC(class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Final Accuracy:", accuracy_score(y_test, y_pred))

pickle.dump(model, open("spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Final model trained with modern spam examples!")
