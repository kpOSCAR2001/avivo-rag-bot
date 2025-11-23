# Avivo RAG Bot (Telegram Mini-RAG)

This project is a lightweight GenAI **Telegram bot** that answers questions using a small text knowledge base via a Mini-RAG (Retrieval-Augmented Generation) pipeline.

It was implemented as part of an **Associate Data Scientist** assessment.

---

## 🔍 What the bot does

- The bot runs on **Telegram** (e.g. `@dinesh_avivo_rag_bot`).
- Commands:
  - `/start` – show welcome message
  - `/help` – show available commands
  - `/ask <question>` – ask a question about the stored documents

Under the hood, the bot:

1. Loads Markdown files from the `data/` directory.
2. Splits each document into chunks.
3. Embeds each chunk using a **SentenceTransformer** model (`all-MiniLM-L6-v2`).
4. Stores chunk embeddings in a local **SQLite** database (`embeddings.db`).
5. When a user calls `/ask <question>`:
   - The question is embedded
   - Top-k most similar chunks are retrieved from SQLite
   - A context block is built from the retrieved chunks
   - The context is sent to an LLM (OpenAI Chat Completions)
   - If the OpenAI quota is exhausted or an error occurs, the bot falls back to returning the most relevant context snippets instead of failing.

This demonstrates a complete minimal RAG workflow end-to-end.

---

## 🧱 Tech Stack

- **Language:** Python
- **Bot Framework:** `python-telegram-bot`
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Storage:** SQLite (embeddings stored as BLOB)
- **LLM:** OpenAI Chat Completions API (`gpt-4.1-mini`) with fallback logic
- **Config:** `.env` for secrets

---

## 📁 Project Structure

```text
avivo_rag_bot/
│
├── app.py           # Telegram bot entrypoint (/start, /help, /ask)
├── rag.py           # RAG logic: chunk → embed → retrieve → answer/fallback
├── db.py            # SQLite helper for storing and loading embeddings
├── requirements.txt # Python dependencies
├── .env             # TELEGRAM_BOT_TOKEN, OPENAI_API_KEY (not committed)
│
└── data/
    ├── doc1.md
    ├── doc2.md
    └── doc3.md
