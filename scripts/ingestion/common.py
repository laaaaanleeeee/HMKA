"""Shared paths and helpers for the ingestion scripts."""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from firecrawl import Firecrawl

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

URL_FILE = DATA_DIR / "drug_urls.json"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHUNKS_FILE = DATA_DIR / "chunks" / "chunks.jsonl"

MAX_CONCURRENCY = 2
BATCH_TIMEOUT_SECONDS = 900


def drug_id_from_url(url: str) -> str | None:
    """Return a stable ID, e.g. .../thuoc-55052/beatil.aspx -> drug_55052."""
    match = re.search(r"/thuoc-(\d+)/[^/]+\.aspx$", url)
    return f"drug_{match.group(1)}" if match else None


def load_urls() -> list[str]:
    if not URL_FILE.exists():
        return []

    return json.loads(URL_FILE.read_text(encoding="utf-8"))


def create_client() -> Firecrawl:
    load_dotenv(ROOT_DIR / ".env")
    api_key = (os.getenv("FIRECRAWL_API_KEY") or "").strip()

    if not api_key:
        raise SystemExit("FIRECRAWL_API_KEY is not set.")

    return Firecrawl(api_key=api_key)


def scrape_batch(client: Firecrawl, urls: list[str], output: str) -> list:
    """Scrape URLs in one job. Failed pages are missing from the result."""
    job = client.batch_scrape(
        urls,
        formats=[output],
        only_main_content=True,
        # "basic" costs one credit per page; other proxies can cost more.
        proxy="basic",
        max_concurrency=MAX_CONCURRENCY,
        poll_interval=3,
        wait_timeout=BATCH_TIMEOUT_SECONDS,
    )

    return [
        page
        for page in job.data
        if page.metadata
        and page.metadata.source_url
        and (page.metadata.status_code or 200) == 200
    ]
