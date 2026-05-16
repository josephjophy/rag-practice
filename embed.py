import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/knowledge.txt"
INDEX_PATH = "data/index.faiss"
CHUNKS_PATH = "data/chunks.pkl"

def load_text(path):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()

def create_chunks(text):
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    return chunks

def main():
    print("Loading knowledge base...")
    text = load_text(DATA_PATH)

    print("Creating chunks...")
    chunks = create_chunks(text)

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Creating embeddings...")
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings, dtype="float32")

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print("Saving index and chunks...")
    faiss.write_index(index, INDEX_PATH)

    with open(CHUNKS_PATH, "wb") as file:
        pickle.dump(chunks, file)

    print("Done. Index created successfully.")

if __name__ == "__main__":
    main()
