import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from rag import build_embeddings_index, make_rag_answer

load_dotenv()
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(level=logging.INFO)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 Avivo RAG Bot Ready!\n\n"
        "Commands:\n"
        "/ask <question> - Ask the bot\n"
        "/help - Show help menu\n"
        "\nExample: /ask What does AvivoAI do?"
    )


async def ask(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        return await update.message.reply_text("Usage: /ask <question>")

    query = " ".join(context.args)
    await update.message.reply_text("🔍 Searching...")

    answer = make_rag_answer(query)
    await update.message.reply_text(answer)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 Avivo RAG Bot Commands:\n"
        "/start - Welcome message\n"
        "/ask <question> - Ask a question about the documents\n"
        "/help - Show this help menu"
    )


async def unknown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Unknown command 🤔\nTry: /ask /start /help"
    )


def main():
    if not BOT_TOKEN:
        raise ValueError("Missing TELEGRAM_BOT_TOKEN in .env ❌")

    build_embeddings_index()

    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("ask", ask))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.COMMAND, unknown))

    print("🤖 Bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
