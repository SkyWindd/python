import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import json
import re

MODEL_DIR = "models"
EMB_MODEL = "paraphrase-MiniLM-L6-v2"

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\u00C0-\u017F]", " ", text)
    return " ".join(text.split())

class ChatbotSimple:
    def __init__(self):
        self.vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
        self.svm = pickle.load(open("models/intent_model.pkl", "rb"))

        meta = pickle.load(open("models/retriever_meta.pkl", "rb"))
        self.sentences = meta["sentences"]
        self.responses = meta["responses"]

        self.embs = np.load("models/embeddings.npy")
        self.knn = pickle.load(open("models/knn.pkl", "rb"))

        self.embedder = SentenceTransformer(EMB_MODEL)
        self.intents = json.load(open("data/intents.json", "r", encoding="utf-8"))["intents"]

    def predict_intent(self, text):
        X = self.vectorizer.transform([normalize(text)])
        return self.svm.predict(X)[0]

    def retrieve(self, text):
        emb = self.embedder.encode([text], convert_to_numpy=True)
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        dist, idx = self.knn.kneighbors(emb_norm, 1)
        euclid = float(dist[0][0])
        cos_sim = 1 - (euclid**2) / 2
        return cos_sim, self.responses[int(idx[0][0])]

    def respond(self, text):
        cos, ans = self.retrieve(text)
        if cos > 0.78:
            return ans
        
        intent = self.predict_intent(text)
        for it in self.intents:
            if it["tag"] == intent:
                return it["responses"][0]

        return "Mình chưa hiểu câu hỏi, bạn có thể nói rõ hơn không ạ?"

if __name__ == "__main__":
    bot = ChatbotSimple()
    print("Chatbot sẵn sàng. Gõ 'exit' để thoát.")
    while True:
        q = input("Bạn> ").strip()
        if q.lower() == "exit":
            break
        print("Bot>", bot.respond(q))
