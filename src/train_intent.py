import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.preprocessing import normalize_text

def load_intents(path="data/intents.json"):
    j = json.load(open(path, "r", encoding="utf-8"))
    rows = []

    for it in j["intents"]:
        tag = it["tag"]
        for p in it["patterns"]:
            rows.append({"text": normalize_text(p), "tag": tag})

    return pd.DataFrame(rows)

def main():
    df = load_intents()
    X = df["text"].values
    y = df["tag"].values

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    clf = LinearSVC()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))

    pickle.dump(clf, open("models/intent_model.pkl", "wb"))
    pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

    print("Model saved successfully!")

if __name__ == "__main__":
    main()
