import os
import pickle
import shutil
import time
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"
VECTOR_STORE_DIR = "vector_store"
STORE_PATH = os.path.join(VECTOR_STORE_DIR, "store.pkl")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

def chunk_text(text, words_per_chunk=100, overlap=30):
    """
    Splits text into overlapping chunks, respecting paragraph boundaries.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        words = para.split()
        if len(words) < 10:
            chunks.append(para)
            continue
            
        for i in range(0, len(words), words_per_chunk - overlap):
            chunk = " ".join(words[i:i + words_per_chunk])
            chunks.append(chunk)
            
    return chunks

def process_documents(file_paths):
    chunks = []
    chunk_sources = []
    file_stats = []
    
    for path in file_paths:
        try:
            reader = PdfReader(path)
            num_pages = len(reader.pages)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    page_chunks = chunk_text(text.strip())
                    for j, c in enumerate(page_chunks):
                        chunks.append(c)
                        chunk_sources.append({
                            "file": os.path.basename(path),
                            "page": i + 1,
                            "section": j + 1
                        })
            file_stats.append({
                "name": os.path.basename(path),
                "pages": num_pages
            })
        except Exception as e:
            print(f"Error reading {path}: {e}")

    if not chunks:
        return 0, 0, []
        
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(chunks)
    
    store_data = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "chunks": chunks,
        "chunk_sources": chunk_sources,
        "file_stats": file_stats
    }
    
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store_data, f)
        
    return len(file_paths), len(chunks), file_stats

def load_vector_store():
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH, "rb") as f:
            return pickle.load(f)
    return None

def clear_vector_store():
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    if os.path.exists(DATA_DIR):
        for f in os.listdir(DATA_DIR):
            os.remove(os.path.join(DATA_DIR, f))

def answer_question(question: str, top_k=5, threshold=0.05) -> dict:
    start_time = time.time()
    store = load_vector_store()
    
    if not store:
        return {
            "found": False,
            "answer": "No documents indexed. Please upload files first.",
            "sources": [],
            "time_taken": round(time.time() - start_time, 3)
        }
    
    vectorizer = store["vectorizer"]
    tfidf_matrix = store["tfidf_matrix"]
    chunks = store["chunks"]
    chunk_sources = store["chunk_sources"]
    
    question_vec = vectorizer.transform([question])
    similarities = cosine_similarity(question_vec, tfidf_matrix).flatten()
    
    # Get top_k indices sorted by similarity
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        score = similarities[idx]
        if score >= threshold:
            results.append({
                "chunk": chunks[idx],
                "meta": chunk_sources[idx],
                "score": round(score * 100, 1)
            })
            
    if not results:
        return {
            "found": False,
            "answer": "I could not find a highly relevant match in the uploaded academic documents.",
            "sources": [],
            "time_taken": round(time.time() - start_time, 3)
        }
        
    best_match = results[0]
    
    return {
        "found": True,
        "answer": best_match["chunk"],
        "sources": results,
        "time_taken": round(time.time() - start_time, 3)
    }
    
def get_stats():
    store = load_vector_store()
    if not store:
        return {"files": 0, "chunks": 0, "file_list": []}
    return {
        "files": len(store.get("file_stats", [])),
        "chunks": len(store["chunks"]),
        "file_list": store.get("file_stats", [])
    }
