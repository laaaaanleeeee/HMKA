"""Download every collected drug page as Markdown.

Files are named after the drug ID in the URL. Pages that already exist are
skipped, so running the script again only retries what is missing.
"""

from common import (
    RAW_DIR,
    create_client,
    drug_id_from_url,
    load_urls,
    scrape_batch,
)

BATCH_SIZE = 20


def main():
    urls = load_urls()

    if not urls:
        raise SystemExit("No URLs found. Run collect_urls.py first.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    def raw_file(url):
        return RAW_DIR / f"{drug_id_from_url(url)}.md"

    pending = [url for url in urls if not raw_file(url).exists()]
    print(f"Total: {len(urls)} | Remaining: {len(pending)}", flush=True)

    client = create_client() if pending else None

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]

        for page in scrape_batch(client, batch, "markdown"):
            if page.markdown and page.metadata.source_url in batch:
                raw_file(page.metadata.source_url).write_text(
                    page.markdown, encoding="utf-8"
                )

        saved = sum(raw_file(url).exists() for url in urls)
        print(f"Saved {saved}/{len(urls)}", flush=True)

    missing = [url for url in urls if not raw_file(url).exists()]
    print(f"Finished. Missing pages: {len(missing)}")

    for url in missing:
        print(f"  {url}")


if __name__ == "__main__":
    main()
