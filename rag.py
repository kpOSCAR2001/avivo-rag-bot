import os
from pathlib import Path
from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from db import init_db, insert_chunk, get_all_chunks

load_dotenv()

DATA_DIR = Path("data")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embedder = None
_openai_client = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL)
    return _embedder


def get_openai_client():
    global _openai_client
    if _openai_client is None:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY missing from .env")
        _openai_client = OpenAI(api_key=key)
    return _openai_client


def load_docs() -> List[Tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf-8")) for p in DATA_DIR.glob("*.md")]


def chunk(text: str, max_words=200):
    sentences = text.split(". ")
    parts, cur, wc = [], [], 0
    for s in sentences:
        w = len(s.split())
        if wc + w > max_words:
            parts.append(". ".join(cur))
            cur, wc = [], 0
        cur.append(s)
        wc += w
    if cur:
        parts.append(". ".join(cur))
    return parts


def build_embeddings_index():
    init_db()
    if get_all_chunks():
        return

    embedder = get_embedder()
    docs = load_docs()
    for name, text in docs:
        segments = chunk(text)
        embs = embedder.encode(segments)
        for seg, emb in zip(segments, embs):
            insert_chunk(name, seg, emb)


def cosine(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10))


def retrieve(query, k=3):
    embedder = get_embedder()
    q_vec = embedder.encode([query])[0]
    scored = [(cosine(q_vec, emb), n, t) for _, n, t, emb in get_all_chunks()]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def make_rag_answer(query: str) -> str:
    top = retrieve(query)
    if not top:
        return "📭 No relevant information found."

    context = "\n\n".join([f"[{n}] {t}" for _, n, t in top])
    prompt = f"CONTEXT:\n{context}\n\nQUESTION: {query}\nANSWER:"

    try:
        client = get_openai_client()
        res = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.1,
        )
        return res.choices[0].message.content.strip()

    except RateLimitError:
        return "⚠️ API quota exceeded! Relevant snippets:\n\n" + context

    except Exception:
        return "❌ AI failed. Top matches:\n\n" + context
