import pdfplumber
import faiss
import os
import numpy as np
from .embeddings import embed
from .chat import chat

VECTOR_PATH = "data/vectorstore/index.faiss"

def load_pdf_text(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def chunk_text(text, size=500):
    return [text[i:i+size] for i in range(0, len(text), size)]

def build_index(chunks):
    vectors = embed(chunks)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, VECTOR_PATH)
    return chunks, index

def ask_pdf(pdf_path, question):
    text = load_pdf_text(pdf_path)
    chunks = chunk_text(text)
    chunks, index = build_index(chunks)

    q_vec = embed([question])
    _, ids = index.search(q_vec, 3)
    context = "\n".join([chunks[i] for i in ids[0]])

    prompt = f"Answer using the context:\n{context}\n\nQuestion:{question}"
    return chat(prompt)
