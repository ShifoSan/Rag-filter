import argparse
import hashlib
import json
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from pymongo import MongoClient, ReplaceOne

DATASET_PATH = Path(__file__).resolve().parent / "rag_dataset_clean.json"
DATABASE_NAME = "silk_bot"
COLLECTION_NAME = "GPT_Dataset"
EMBEDDING_MODEL = "gemini-embedding-2"
EXPECTED_DIM = 3072
NORM_MIN = 0.99
NORM_MAX = 1.01
MAX_WORKERS = 4
MAX_RETRIES = 6
BASE_BACKOFF_SEC = 1.0
MAX_BACKOFF_SEC = 30.0
BULK_BATCH_SIZE = 100
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
RETRYABLE_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "internal",
    "rate limit",
    "timed out",
    "connection reset",
)


def sanitize_message(message: str, secrets: tuple[str, ...]) -> str:
    cleaned = message
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "<REDACTED>")
    return cleaned


def load_and_validate_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty JSON array in {path.name}")

    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Record at index {idx} is not an object")

        for field in ("id", "category", "title", "rag_text"):
            val = item.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Record at index {idx} has missing/empty '{field}'")

        chunk_id = item["id"]
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk id detected: {chunk_id}")
        seen_ids.add(chunk_id)

        subgroup = item.get("subgroup")
        if subgroup is not None and not isinstance(subgroup, str):
            raise ValueError(f"Record {chunk_id} has non-string 'subgroup'")

        url = item.get("url")
        if url is not None and not isinstance(url, str):
            raise ValueError(f"Record {chunk_id} has non-string 'url'")

        embedded_text = f"title: {item['title']} | text: {item['rag_text']}"
        content_hash = hashlib.sha256(embedded_text.encode("utf-8")).hexdigest()

        records.append(
            {
                "_id": chunk_id,
                "category": item["category"],
                "subgroup": subgroup,
                "title": item["title"],
                "source": "mongodb_builds" if item["category"] == "Builds" else "trello",
                "url": url,
                "rag_text": item["rag_text"],
                "embedded_text": embedded_text,
                "content_hash": content_hash,
            }
        )

    return records


def is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    text = str(exc).lower()
    return any(marker in text for marker in RETRYABLE_MARKERS)


def validate_embedding(values: Any, chunk_id: str) -> list[float]:
    if not values or len(values) != EXPECTED_DIM:
        actual = 0 if not values else len(values)
        raise ValueError(f"{chunk_id}: expected {EXPECTED_DIM} dims, got {actual}")

    vec = [float(x) for x in values]
    if not all(math.isfinite(x) for x in vec):
        raise ValueError(f"{chunk_id}: embedding contains non-finite values")

    norm = math.sqrt(sum(x * x for x in vec))
    if not (NORM_MIN <= norm <= NORM_MAX):
        raise ValueError(f"{chunk_id}: L2 norm {norm:.6f} outside [{NORM_MIN}, {NORM_MAX}]")
    return vec


class EmbedderPool:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._local = threading.local()

    def _get_client(self) -> genai.Client:
        client = getattr(self._local, "client", None)
        if client is None:
            client = genai.Client(api_key=self._api_key)
            self._local.client = client
        return client

    def embed_one(self, record: dict[str, Any]) -> list[float]:
        chunk_id = record["_id"]
        text = record["embedded_text"]
        last_exc: Exception | None = None

        for attempt in range(MAX_RETRIES):
            try:
                client = self._get_client()
                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=text,
                )
                if not response.embeddings:
                    raise RuntimeError(f"{chunk_id}: empty embeddings response")
                return validate_embedding(response.embeddings[0].values, chunk_id)
            except Exception as exc:
                last_exc = exc
                if attempt == MAX_RETRIES - 1 or not is_retryable_error(exc):
                    raise
                delay = min(MAX_BACKOFF_SEC, BASE_BACKOFF_SEC * (2**attempt))
                delay += random.uniform(0.0, 0.5)
                time.sleep(delay)

        raise RuntimeError(f"{chunk_id}: failed after {MAX_RETRIES} retries") from last_exc


def fetch_existing_metadata(collection: Any) -> dict[str, dict[str, Any]]:
    cursor = collection.find(
        {},
        {"_id": 1, "content_hash": 1, "embedding_model": 1},
    )
    return {doc["_id"]: doc for doc in cursor}


def classify_records(
    records: list[dict[str, Any]],
    existing: dict[str, dict[str, Any]],
    force: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, list[str]]:
    to_add: list[dict[str, Any]] = []
    to_update: list[dict[str, Any]] = []
    skipped = 0

    for record in records:
        doc_id = record["_id"]
        prev = existing.get(doc_id)
        if prev is None:
            to_add.append(record)
        elif (
            not force
            and prev.get("content_hash") == record["content_hash"]
            and prev.get("embedding_model") == EMBEDDING_MODEL
        ):
            skipped += 1
        else:
            to_update.append(record)

    dataset_ids = {r["_id"] for r in records}
    prune_ids = sorted(doc_id for doc_id in existing if doc_id not in dataset_ids)
    return to_add, to_update, skipped, prune_ids


def build_document(record: dict[str, Any], embedding: list[float]) -> dict[str, Any]:
    return {
        "_id": record["_id"],
        "category": record["category"],
        "subgroup": record["subgroup"],
        "title": record["title"],
        "source": record["source"],
        "url": record["url"],
        "rag_text": record["rag_text"],
        "embedding": embedding,
        "embedding_model": EMBEDDING_MODEL,
        "content_hash": record["content_hash"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def upsert_documents(collection: Any, docs: list[dict[str, Any]]) -> int:
    upserted_total = 0
    for start in range(0, len(docs), BULK_BATCH_SIZE):
        batch = docs[start : start + BULK_BATCH_SIZE]
        ops = [ReplaceOne({"_id": doc["_id"]}, doc, upsert=True) for doc in batch]
        result = collection.bulk_write(ops, ordered=False)
        upserted_total += result.upserted_count + result.matched_count
    return upserted_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed rag_dataset_clean.json and ingest into silk_bot.GPT_Dataset."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report planned add/update/skip/prune counts without API or write calls.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and overwrite all chunks even when content_hash and model match.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete MongoDB documents whose _id is absent from rag_dataset_clean.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.monotonic()

    mongo_uri = os.environ.get("MONGO_URI", "").strip()
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not mongo_uri:
        print("Error: MONGO_URI environment variable is missing.", flush=True)
        return 1
    if not args.dry_run and not gemini_api_key:
        print("Error: GEMINI_API_KEY environment variable is missing.", flush=True)
        return 1

    secrets = (mongo_uri, gemini_api_key)

    try:
        records = load_and_validate_dataset(DATASET_PATH)
    except Exception as exc:
        print(f"Dataset validation failed: {sanitize_message(str(exc), secrets)}", flush=True)
        return 1

    client: MongoClient[dict[str, Any]] | None = None
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
        collection = client[DATABASE_NAME][COLLECTION_NAME]
        existing = fetch_existing_metadata(collection)
        to_add, to_update, skipped, prune_ids = classify_records(
            records, existing, force=args.force
        )
        pending = to_add + to_update

        if args.dry_run:
            elapsed = time.monotonic() - started
            print(
                f"DRY-RUN loaded={len(records)} add={len(to_add)} update={len(to_update)} "
                f"skipped={skipped} to_embed={len(pending)} "
                f"prune_candidates={len(prune_ids)} prune_enabled={args.prune} "
                f"existing_docs={len(existing)} elapsed_s={elapsed:.2f}",
                flush=True,
            )
            return 0

        embedded_docs: list[dict[str, Any]] = []
        errors: list[tuple[str, str]] = []

        if pending:
            pool = EmbedderPool(gemini_api_key)
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                future_map = {
                    executor.submit(pool.embed_one, rec): rec for rec in pending
                }
                for future in as_completed(future_map):
                    rec = future_map[future]
                    try:
                        vec = future.result()
                        embedded_docs.append(build_document(rec, vec))
                    except Exception as exc:
                        msg = sanitize_message(f"{type(exc).__name__}: {exc}", secrets)
                        errors.append((rec["_id"], msg))

        upserted = 0
        if embedded_docs:
            upserted = upsert_documents(collection, embedded_docs)

        pruned = 0
        if args.prune and prune_ids:
            delete_result = collection.delete_many({"_id": {"$in": prune_ids}})
            pruned = delete_result.deleted_count

        final_count = collection.count_documents({})
        elapsed = time.monotonic() - started

        print(
            f"INGEST loaded={len(records)} add={len(to_add)} update={len(to_update)} "
            f"skipped={skipped} embedded={len(embedded_docs)} upserted={upserted} "
            f"pruned={pruned} prune_candidates={len(prune_ids)} errors={len(errors)} "
            f"final_doc_count={final_count} elapsed_s={elapsed:.2f}",
            flush=True,
        )

        if errors:
            for chunk_id, msg in errors[:10]:
                print(f"  ERROR {chunk_id}: {msg[:240]}", flush=True)
            return 1
        return 0
    except Exception as exc:
        msg = sanitize_message(f"{type(exc).__name__}: {exc}", secrets)
        print(f"Ingestion failed: {msg[:300]}", flush=True)
        return 1
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    raise SystemExit(main())
