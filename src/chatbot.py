import json
import pickle
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from transformers import T5ForConditionalGeneration, T5TokenizerFast

class Chatbot:
    def __init__(self):
        # ------- Load intent classifier -------
        self.vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
        self.svm = pickle.load(open("models/intent_model.pkl", "rb"))

        # ------- Load retriever (SBERT + KNN) -------
        meta = pickle.load(open("models/retriever_meta.pkl", "rb"))
        self.sentences = meta["sentences"]
        self.responses = meta["responses"]

        self.embs = np.load("models/embeddings.npy")
        self.knn = pickle.load(open("models/knn.pkl", "rb"))
        self.embedder = SentenceTransformer("paraphrase-MiniLM-L6-v2")

        # ------- Load intents -------
        self.intents = json.load(open("data/intents.json", "r", encoding="utf-8"))["intents"]

        # ------- Load T5-small (fallback generator) -------
        print("Loading T5-small...")
        self.tok = T5TokenizerFast.from_pretrained("t5-small")
        self.t5 = T5ForConditionalGeneration.from_pretrained("t5-small")
        print("T5-small loaded!")

    # -----------------------------
    # Normalize text
    # -----------------------------
    def normalize(self, t):
        t = t.lower()
        t = re.sub(r"[^a-z0-9\s\u00C0-\u017F]", " ", t)
        return " ".join(t.split())

    # -----------------------------
    # Intent Prediction (SVM)
    # -----------------------------
    def predict_intent(self, text):
        X = self.vectorizer.transform([self.normalize(text)])
        return self.svm.predict(X)[0]

    # -----------------------------
    # Retrieval via SBERT + KNN
    # -----------------------------
    def retrieve(self, text):
        emb = self.embedder.encode([text], convert_to_numpy=True)
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        dist, idx = self.knn.kneighbors(emb_norm, 1)
        eu = float(dist[0][0])
        cos = 1 - (eu * eu) / 2
        return cos, self.responses[int(idx[0][0])]

    # -----------------------------
    # Generator: T5-small
    # -----------------------------
    def generate_answer(self, text):
        prompt = f"Trả lời ngắn gọn, thân thiện: {text}"
        input_ids = self.tok.encode(prompt, return_tensors="pt")

        output = self.t5.generate(
            input_ids,
            max_length=50,
            num_beams=4,
            early_stopping=True
        )

        return self.tok.decode(output[0], skip_special_tokens=True)

    # -----------------------------
    # Main Chatbot Handler
    # -----------------------------
    def handle(self, text):
        # 1) Try retrieval
        cos, ans = self.retrieve(text)
        if cos > 0.78:
            return ans
        
        # 2) Try intent template
        intent = self.predict_intent(text)
        for it in self.intents:
            if it["tag"] == intent:
                return it["responses"][0]

        # 3) Fallback → use T5 generator
        return self.generate_answer(text)
