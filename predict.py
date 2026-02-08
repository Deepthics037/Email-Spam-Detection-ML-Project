import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9₹$£\s]", " ", text)
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

def predict_spam(message):
    cleaned = clean_text(message)
    X = vectorizer.transform([cleaned])
    pred = model.predict(X)
    return "Spam" if pred[0] == 1 else "Not Spam"

msg = input("Enter email message: ")
print("Prediction:", predict_spam(msg))
