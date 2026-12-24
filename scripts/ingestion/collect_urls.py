"""Collect drug page URLs from the listing pages."""

import json

from common import (
    DATA_DIR,
    URL_FILE,
    create_client,
    drug_id_from_url,
    load_urls,
    scrape_batch,
)

BASE_URL = "https://thuocbietduoc.com.vn/thuoc/drgsearch.aspx"

TARGET_SAMPLES = 500
MAX_PAGES = 50
PAGES_PER_BATCH = 5

STATE_FILE = DATA_DIR / "crawl_state.json"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Keyed by drug ID so one drug never appears twice.
    drug_urls = {drug_id_from_url(url): url for url in load_urls()}

    done_pages = set()
    if STATE_FILE.exists():
        done_pages = set(
            json.loads(STATE_FILE.read_text(encoding="utf-8"))["done_pages"]
        )

    pending = [p for p in range(1, MAX_PAGES + 1) if p not in done_pages]
    client = create_client()

    while pending and len(drug_urls) < TARGET_SAMPLES:
        pages, pending = pending[:PAGES_PER_BATCH], pending[PAGES_PER_BATCH:]
        page_urls = {
            BASE_URL if page == 1 else f"{BASE_URL}?page={page}": page
            for page in pages
        }

        results = {
            result.metadata.source_url: result
            for result in scrape_batch(client, list(page_urls), "links")
        }

        for url, page in page_urls.items():
            links = results[url].links if url in results else None

            if not links:
                print(f"Page {page}: FAILED, run again to retry")
                continue

            for link in links:
                drug_id = drug_id_from_url(link)
                if drug_id and len(drug_urls) < TARGET_SAMPLES:
                    drug_urls.setdefault(drug_id, link)

            done_pages.add(page)

        URL_FILE.write_text(
            json.dumps(
                list(drug_urls.values()), ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        STATE_FILE.write_text(
            json.dumps({"done_pages": sorted(done_pages)}),
            encoding="utf-8",
        )
        print(f"Pages {pages}: {len(drug_urls)} unique URLs", flush=True)

    print(f"Finished: {len(drug_urls)} URLs saved to {URL_FILE}")


if __name__ == "__main__":
    main()
