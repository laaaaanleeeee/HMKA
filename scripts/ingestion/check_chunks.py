"""Check the quality of the generated chunks."""

import json
from collections import Counter

from common import CHUNKS_FILE, drug_id_from_url, load_urls

MIN_CONTENT_LENGTH = 10
MAX_CONTENT_LENGTH = 1000
REQUIRED_FIELDS = {
    "drug_id",
    "drug_name",
    "section",
    "source_url",
    "chunk_index",
}


def main():
    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    metadatas = [chunk["metadata"] for chunk in chunks]
    contents = [chunk["text"].split("\n\n", 1)[1] for chunk in chunks]
    documents = {item["drug_id"] for item in metadatas}
    keys = Counter(
        (item["drug_id"], item["section"], item["chunk_index"])
        for item in metadatas
    )

    problems = {
        "Collected drugs without chunks": len(
            {drug_id_from_url(url) for url in load_urls()} - documents
        ),
        "Missing metadata": sum(
            not REQUIRED_FIELDS.issubset(item) for item in metadatas
        ),
        "Unknown drug name": sum(
            item["drug_name"] == "Unknown" for item in metadatas
        ),
        "Wrong source URL": sum(
            drug_id_from_url(item["source_url"]) != item["drug_id"]
            for item in metadatas
        ),
        "Duplicate chunk IDs": sum(count > 1 for count in keys.values()),
        "Too long": sum(len(c) > MAX_CONTENT_LENGTH for c in contents),
    }

    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Average length: {sum(map(len, contents)) / len(contents):.0f}")
    print(
        "Very short (info only): "
        f"{sum(len(c) < MIN_CONTENT_LENGTH for c in contents)}"
    )

    print("\nTop sections:")
    for section, count in Counter(
        item["section"] for item in metadatas
    ).most_common(15):
        print(f"{count:6d}  {section}")

    print("\nProblems:")
    for name, count in problems.items():
        print(f"{count:6d}  {name}")

    print("\nSTATUS:", "CHECK" if any(problems.values()) else "PASS")


if __name__ == "__main__":
    main()
