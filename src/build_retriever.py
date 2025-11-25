import os
import json
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np

DATA_PATH = "data/intents.json"
MODEL_DIR = "models"
EMB_MODEL = "paraphrase-MiniLM-L6-v2"
os.makedirs(MODEL_DIR, exist_ok=True)

def gather_sentences(path=DATA_PATH):
    j = json.load(open(path, "r", encoding="utf-8"))
    sentences = []
    responses = []
    for it in j["intents"]:
        for p in it["patterns"]:
            sentences.append(p)
            responses.append(it["responses"][0])
    return sentences, responses

def main():
    sents, responses = gather_sentences()
    model = SentenceTransformer(EMB_MODEL)
    
    emb = model.encode(sents, show_progress_bar=True, convert_to_numpy=True)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / (norms + 1e-9)

    knn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    knn.fit(emb_norm)

    with open(os.path.join(MODEL_DIR, "retriever_meta.pkl"), "wb") as f:
        pickle.dump({"sentences": sents, "responses": responses}, f)

    with open(os.path.join(MODEL_DIR, "embeddings.npy"), "wb") as f:
        np.save(f, emb_norm)

    with open(os.path.join(MODEL_DIR, "knn.pkl"), "wb") as f:
        pickle.dump(knn, f)

    print("✓ Retriever đã tạo xong.")

if __name__ == "__main__":
    main()
