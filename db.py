import sqlite3
import pickle
from pathlib import Path

DB = Path("embeddings.db")


def connect():
    return sqlite3.connect(DB)


def init_db():
    conn = connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            doc_name TEXT,
            chunk_text TEXT,
            embedding BLOB
        )
    """)
    conn.commit()
    conn.close()


def insert_chunk(doc, text, emb):
    conn = connect()
    conn.execute(
        "INSERT INTO chunks (doc_name, chunk_text, embedding) VALUES (?, ?, ?)",
        (doc, text, pickle.dumps(emb)),
    )
    conn.commit()
    conn.close()


def get_all_chunks():
    conn = connect()
    rows = conn.execute("SELECT id, doc_name, chunk_text, embedding FROM chunks").fetchall()
    conn.close()
    return [(i, n, t, pickle.loads(e)) for i, n, t, e in rows]
