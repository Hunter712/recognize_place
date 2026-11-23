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
log = logging.getLogger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_PARAMS = {"countrycodes": "ua", "format": "json", "limit": 5, "addressdetails": 1}
PLACE_TYPES = {"city", "town", "village", "hamlet", "suburb", "borough",
               "municipality", "state", "county", "district", "region"}
LOCATION_LABELS = {"LOC", "GPE", "FAC"}
LOCATION_PREPOSITIONS = {
    "у", "в", "до", "з", "із", "зі", "через", "біля", "поблизу", "навколо", "під", "над", "від",
    "во", "из", "изо", "около", "возле", "вблизи", "вокруг"
}

nlp_uk: spacy.Language = None
nlp_ru: spacy.Language = None
client: httpx.AsyncClient = None
sem = asyncio.Semaphore(1)
cache: dict[str, dict | None] = {}
dp = Dispatcher()


# ── Nominatim ────────────────────────────────────────────────

async def _query(text: str) -> dict | None:
    """Rate-limited & cached Nominatim lookup. Returns first settlement hit or None."""
    if text in cache:
        return cache[text]
    async with sem:
        if text in cache:
            return cache[text]
        try:
            r = await client.get(NOMINATIM_URL, params={"q": text, **NOMINATIM_PARAMS})
            if r.status_code == 200:
                hit = next((i for i in r.json()
                            if i.get("addresstype") in PLACE_TYPES
                            or i.get("type") in PLACE_TYPES), None)
                cache[text] = hit
                return hit
        except httpx.RequestError as e:
            log.warning("Nominatim error for '%s': %s", text, e)
        finally:
            await asyncio.sleep(1)
    cache[text] = None
    return None


async def verify(original: str, lemma: str) -> tuple[str, bool]:
    """Verify location against Nominatim trying at most 2 optimized queries."""
    # Best query order: Titlecased lemma first, original form second (if different)
    best_lemma = lemma.title()
    queries = [best_lemma]
    if original.lower() != best_lemma.lower():
        queries.append(original)

    for q in queries:
        hit = await _query(q)
        if hit:
            return hit["display_name"].split(",")[0], True
    return original, False


# ── NLP ──────────────────────────────────────────────────────

def _lemma(tokens) -> str:
    return " ".join(t.lemma_.capitalize() for t in tokens)


def get_models(text: str) -> tuple[spacy.Language, ...]:
    """Select 1 relevant model for long text, or both models for short queries."""
    words = text.split()
    if len(words) <= 3:
        return (nlp_uk, nlp_ru)

    chars = set(text)
    if any(c in chars for c in "ыъэёЫЪЭЁ"):
        return (nlp_ru,)
    if any(c in chars for c in "іїєґІЇЄҐ"):
        return (nlp_uk,)

    w_lower = set(text.lower().split())
    ru_score = len(w_lower & {"и", "в", "во", "из", "как", "что", "это", "был", "были", "сейчас", "или", "но", "возле"})
    uk_score = len(w_lower & {"та", "і", "й", "у", "до", "з", "із", "зі", "як", "що", "це", "був", "були", "зараз", "чи"})
    return (nlp_ru,) if ru_score > uk_score else (nlp_uk,)


def extract_candidates(text: str) -> dict[str, str]:
    """Extract location candidate pairs {surface_form: lemma} from UK or RU text."""
    candidates: dict[str, str] = {}
    clean = text.strip()
    words = clean.split()

    # 0) Direct query: if user enters just 1-3 words (e.g. 'киев', 'кривой рог')
    if 1 <= len(words) <= 3 and all(w.replace("-", "").isalpha() for w in words):
        candidates[clean] = clean.title()

    def add(span_or_tokens):
        toks = [span_or_tokens] if hasattr(span_or_tokens, "lemma_") else list(span_or_tokens)
        candidates.setdefault(" ".join(t.text for t in toks), _lemma(toks))

    # Fast routing: use only 1 model on long texts instead of running both models 4 times
    models = get_models(text)
    for nlp in models:
        doc = nlp(text)

        # 1) Direct NER
        for ent in doc.ents:
            if ent.label_ in LOCATION_LABELS:
                add(ent)

        # Only run Title-cased NER on short texts or if nothing was found (saves CPU)
        if len(words) <= 10 or not candidates:
            cap_doc = nlp(text.title())
            for ent in cap_doc.ents:
                if ent.label_ in LOCATION_LABELS:
                    candidates.setdefault(text[ent.start_char:ent.end_char], _lemma(ent))

        # 2) Consecutive PROPNs outside NER
        ner_indices = {i for ent in doc.ents for i in range(ent.start, ent.end)}
        buf = []
        for tok in doc:
            if tok.pos_ == "PROPN" and tok.i not in ner_indices:
                buf.append(tok)
            elif buf:
                add(buf)
                buf = []
        if buf:
            add(buf)

        # 3) Contextual: Preposition + location / Multi-word ADJ + NOUN
        for i, tok in enumerate(doc):
            if tok.text.lower() in LOCATION_PREPOSITIONS and i + 1 < len(doc):
                nxt = doc[i + 1]
                if nxt.pos_ == "ADJ" and i + 2 < len(doc) and doc[i + 2].pos_ in ("NOUN", "PROPN"):
                    add(doc[i + 1 : i + 3])
                elif nxt.pos_ in ("NOUN", "PROPN") and not nxt.is_stop:
                    add(nxt)
            elif tok.pos_ == "ADJ" and i + 1 < len(doc) and doc[i + 1].pos_ in ("NOUN", "PROPN") and not (tok.is_stop or doc[i + 1].is_stop):
                add(doc[i : i + 2])

    return candidates


# ── Handler ──────────────────────────────────────────────────

@dp.message(F.text)
async def on_message(msg: Message):
    try:
        candidates = extract_candidates(msg.text)
        log.info("msg=%s candidates=%s", msg.message_id, candidates)

        if not candidates:
            return await msg.answer("No geographic entities detected in the text.")

        results = await asyncio.gather(*(verify(o, l) for o, l in candidates.items()))
        locations = [name for name, ok in results if ok]

        if not locations:
            return await msg.answer("No valid geographic locations detected in the text.")

        lines = ["Detected locations:"] + [
            f"- {n}\n  https://www.google.com/maps/search/?api=1&query={quote(n)}"
            for n in locations
        ]
        log.info("Verified %d locations.", len(locations))
        await msg.answer("\n".join(lines))

    except Exception:
        log.exception("Error on message %s", msg.message_id)
        await msg.answer("Произошла ошибка при обработке сообщения.")


# ── Entrypoint ───────────────────────────────────────────────

async def main():
    global nlp_uk, nlp_ru, client

    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        sys.exit("TELEGRAM_TOKEN is not set")

    log.info("Loading NLP models (UK & RU)…")
    nlp_uk = spacy.load("uk_core_news_lg")
    nlp_ru = spacy.load("ru_core_news_md")
    log.info("Models loaded.")

    client = httpx.AsyncClient(
        headers={"User-Agent": "TelegramLocationBot/2.0 (python-bot)"},
        timeout=5.0,
    )
    try:
        await dp.start_polling(Bot(token=token))
    finally:
        await client.aclose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    asyncio.run(main())
