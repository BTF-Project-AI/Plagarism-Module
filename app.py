from fastapi import FastAPI, UploadFile, File, HTTPException
import PyPDF2
import pickle
import numpy as np
import re
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import tempfile
import os

app = FastAPI(title="Advanced Plagiarism Detection API")

# ============================================================
# LOAD CORPUS (ONCE)
# ============================================================
with open("ai_full_corpus_200k.pkl", "rb") as f:
    corpus = pickle.load(f)

corpus_embeddings = np.array([p["embedding"] for p in corpus])

# ============================================================
# LOAD MODEL (ONCE)
# ============================================================
model = SentenceTransformer("all-MiniLM-L6-v2")

# ============================================================
# PDF UTILITIES
# ============================================================
def extract_pdf_text(path):
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text

def remove_references(text):
    patterns = [
        r"\nreferences\b.*",
        r"\nbibliography\b.*",
        r"\nworks cited\b.*"
    ]
    for p in patterns:
        text = re.sub(p, "", text, flags=re.I | re.S)
    return text

def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ============================================================
# CHUNKING
# ============================================================
def chunk_text(text, size=350, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += size - overlap
    return chunks

# ============================================================
# LEXICAL PLAGIARISM
# ============================================================
def ngram_overlap(a, b, n=5):
    def grams(txt):
        tokens = re.findall(r"\w+", txt)
        return set(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    A = grams(a)
    B = grams(b)
    return len(A & B) / len(A) if A else 0.0

# ============================================================
# CORE ENGINE
# ============================================================
def advanced_plagiarism_check(pdf_path, top_k=5):
    raw_text = extract_pdf_text(pdf_path)
    raw_text = remove_references(raw_text)
    text = normalize(raw_text)

    chunks = chunk_text(text)
    matches = []

    for chunk in chunks:
        emb = model.encode(chunk).reshape(1, -1)
        sims = cosine_similarity(emb, corpus_embeddings)[0]
        top_idx = np.argsort(sims)[-top_k:]

        for idx in top_idx:
            paper = corpus[idx]
            lex = ngram_overlap(chunk, paper["abstract"])
            sem = sims[idx]

            if lex < 0.05 and sem < 0.30:
                continue

            score = 0.55 * sem + 0.45 * lex

            matches.append({
                "title": paper["title"],
                "authors": paper["authors"],
                "year": int(paper["year"]),
                "hybrid_score": float(round(score, 3)),
                "semantic": float(round(sem, 3)),
                "lexical": float(round(lex, 3)),
                "text": chunk[:350] + "..."
            })


    merged = {}
    for m in matches:
        t = m["title"]
        if t not in merged or m["hybrid_score"] > merged[t]["hybrid_score"]:
            merged[t] = m

    return sorted(
        merged.values(),
        key=lambda x: x["hybrid_score"],
        reverse=True
    )[:top_k]

# ============================================================
# API ENDPOINT
# ============================================================
@app.post("/check-plagiarism")
async def check_plagiarism(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        results = advanced_plagiarism_check(tmp_path)
        return {
            "matches": results,
            "total_matches": len(results)
        }
    finally:
        os.remove(tmp_path)
