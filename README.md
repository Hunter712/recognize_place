# 📍 Recognize Place Bot

A Telegram bot that extracts geographical locations from Ukrainian and Russian text and verifies them using OpenStreetMap (Nominatim).

## Features & Workflow

1. **Text Processing & Language Routing:** Automatically handles input in Ukrainian and Russian, choosing the specialized NLP model.
2. **Entity Recognition (NER):** Uses **spaCy** (`uk_core_news_lg` and `ru_core_news_md`) with support for lowercase names, prepositional contexts, and multi-word settlements.
3. **Lemmatization & Geocoding:** Candidates are converted to their nominative forms and validated asynchronously against the **OpenStreetMap Nominatim API** (rate-limited to 1 req/sec).
4. **Result Presentation:** Returns confirmed settlements/locations along with direct Google Maps search links.

## Tech Stack

- **aiogram 3** — Telegram Bot API framework
- **spaCy** — NLP pipeline (`uk_core_news_lg` and `ru_core_news_md`)
- **httpx** — Asynchronous HTTP client
- **python-dotenv** — Environment configuration

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download uk_core_news_lg
python -m spacy download ru_core_news_md
```

## Configuration

Create a `.env` file in the root directory:

```env
TELEGRAM_TOKEN=your-telegram-bot-token-from-botfather
```

## Running the Bot

```bash
python main.py
```
