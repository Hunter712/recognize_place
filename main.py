import asyncio
import logging
import os
import sys
from urllib.parse import quote

import httpx
import spacy
from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Configuration
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "TelegramLocationBot/2.0 (python-bot)"}

# Globals initialised at startup
nlp = None
http_client: httpx.AsyncClient | None = None
nominatim_semaphore = asyncio.Semaphore(1)

dp = Dispatcher()


async def verify_location(name: str) -> tuple[str, bool]:
    """
    Query OpenStreetMap Nominatim API to verify if a candidate is a real
    geographic location.  Respects Nominatim rate-limit (max 1 req/sec)
    via a semaphore + sleep.
    """
    async with nominatim_semaphore:
        params = {"q": name, "countrycodes": "ua", "format": "json", "limit": 1}
        try:
            response = await http_client.get(NOMINATIM_URL, params=params)
            if response.status_code == 200 and response.json():
                return name, True
        except httpx.RequestError as exc:
            logger.warning("Nominatim request error for '%s': %s", name, exc)
        finally:
            await asyncio.sleep(1)  # respect Nominatim rate-limit
        return name, False


@dp.message(F.text)
async def handle_forwarded_message(message: Message):
    if not message.text:
        await message.answer("Please send a text message.")
        return

    try:
        logger.info("Received message ID %s: %s", message.message_id, message.text)

        # Step 1: Extract locations using spaCy NER (LOC / GPE / FAC)
        doc = nlp(message.text)
        candidates = {
            ent.text for ent in doc.ents if ent.label_ in ("LOC", "GPE", "FAC")
        }
        logger.info("Extracted NER candidates: %s", candidates)

        if not candidates:
            await message.answer("No geographic entities detected in the text.")
            return

        # Step 2: Validate candidates against Nominatim (rate-limited)
        tasks = [verify_location(candidate) for candidate in candidates]
        results = await asyncio.gather(*tasks)

        # Step 3: Filter verified locations
        verified_locations = [name for name, is_valid in results if is_valid]

        # Step 4: Construct response with Google Maps links
        if verified_locations:
            reply_lines = ["Detected locations:"]
            for loc_name in verified_locations:
                maps_url = (
                    f"https://www.google.com/maps/search/?api=1&query={quote(loc_name)}"
                )
                reply_lines.append(f"- {loc_name}\n  {maps_url}")

            reply_text = "\n".join(reply_lines)
            logger.info("Verified %d locations via Nominatim.", len(verified_locations))
        else:
            reply_text = "No valid geographic locations detected in the text."
            logger.info("No locations verified by Nominatim.")

        await message.answer(reply_text)

    except Exception:
        logger.exception("Error processing message %s", message.message_id)
        await message.answer("Произошла ошибка при обработке сообщения.")


async def main():
    global nlp, http_client

    # --- configuration ---
    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        logger.error("TELEGRAM_TOKEN environment variable is not set.")
        sys.exit(1)

    # --- NLP model (lazy load) ---
    logger.info("Loading NLP model...")
    nlp = spacy.load("uk_core_news_lg")
    logger.info("NLP model loaded successfully.")

    # --- shared HTTP client ---
    http_client = httpx.AsyncClient(headers=HEADERS, timeout=5.0)

    try:
        bot = Bot(token=token)
        logger.info("Bot polling started.")
        await dp.start_polling(bot)
    finally:
        await http_client.aclose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    asyncio.run(main())
