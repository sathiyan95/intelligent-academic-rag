import os
import pickle
import shutil
import time
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"
VECTOR_STORE_DIR = "vector_store"
STORE_PATH = os.path.join(VECTOR_STORE_DIR, "store.pkl")

# Ensure required directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

def chunk_text(text, words_per_chunk=150, overlap=30):
    """
    Splits a large string of text into smaller overlapping chunks.
    This improves semantic search accuracy compared to full-page indexing.
    """
    words = text.split()
    chunks = []
    if not words:
        return chunks
    
    # Sliding window chunking
    for i in range(0, len(words), words_per_chunk - overlap):
        chunk = " ".join(words[i:i + words_per_chunk])
        chunks.append(chunk)
    return chunks

def process_documents(file_paths):
    """
    Reads PDFs, extracts text, chunks it, computes TF-IDF vectors, 
    and saves them to a local pickle file.
    """
    chunks = []
    chunk_sources = []
    
    for path in file_paths:
        try:
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    # Split page into smaller, precise sections
                    page_chunks = chunk_text(text.strip())
                    for j, c in enumerate(page_chunks):
                        chunks.append(c)
                        chunk_sources.append({
                            "file": os.path.basename(path),
                            "page": i + 1,
                            "section": j + 1
                        })
        except Exception as e:
            print(f"Error reading {path}: {e}")

    if not chunks:
        return 0, 0
    
    # Create TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(chunks)
    
    # Prepare the store dictionary with metadata
    store_data = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "chunks": chunks,
        "chunk_sources": chunk_sources,
        "num_files": len(file_paths)
    }
    
    # Save the store locally
    with open(STORE_PATH, "wb") as f:
        pickle.dump(store_data, f)
        
    return len(file_paths), len(chunks)

def load_vector_store():
    """Loads the existing TF-IDF index from disk if it exists."""
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH, "rb") as f:
            return pickle.load(f)
    return None

def clear_vector_store():
    """Deletes the vector store index and raw uploaded data."""
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
        os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    if os.path.exists(DATA_DIR):
        for f in os.listdir(DATA_DIR):
            os.remove(os.path.join(DATA_DIR, f))

def answer_question(question: str) -> dict:
    """Finds the most relevant chunk using cosine similarity and returns metadata."""
    start_time = time.time()
    store = load_vector_store()
    
    if not store:
        return {
            "found": False,
            "answer": "No documents indexed. Please upload files first.",
            "score": 0.0,
            "source_meta": None,
            "time_taken": round(time.time() - start_time, 3)
        }
    
    vectorizer = store["vectorizer"]
    tfidf_matrix = store["tfidf_matrix"]
    chunks = store["chunks"]
    chunk_sources = store["chunk_sources"]
    
    # Vectorize the user's question
    question_vec = vectorizer.transform([question])
    
    # Compute similarity against all stored chunks
    similarities = cosine_similarity(question_vec, tfidf_matrix).flatten()
    
    # Find the single most similar chunk
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    
    # If the score is too low, we assume we don't have a good answer
    if best_score < 0.08: # Confidence threshold
        return {
            "found": False,
            "answer": "I could not find a highly relevant match in the uploaded academic documents.",
            "score": round(best_score * 100, 1),
            "source_meta": None,
            "time_taken": round(time.time() - start_time, 3)
        }
    
    best_chunk = chunks[best_idx]
    best_meta = chunk_sources[best_idx]
    
    return {
        "found": True,
        "answer": best_chunk,
        "score": round(best_score * 100, 1),
        "source_meta": best_meta,
        "time_taken": round(time.time() - start_time, 3)
    }
