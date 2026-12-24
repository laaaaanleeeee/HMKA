"""Split cleaned drug pages into chunks for retrieval."""

import json
import re

from common import (
    CHUNKS_FILE,
    PROCESSED_DIR,
    drug_id_from_url,
    load_urls,
)

CHUNK_SIZE = 1000
DEDUPLICATE_MIN_LENGTH = 200

SKIP_SECTIONS = {
    "Thông tin công ty",
    "Mục lục",
}

SUMMARY_SECTION = "Thông tin nhanh"
INGREDIENT_SECTION = "Thành phần hoạt chất"

# The website shows this HIV drug as the ingredient of a few unrelated
# products, such as Piascledine (avocado and soybean oil).
DEFAULT_INGREDIENT = "abacavir"

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# Bold labels such as "**Quá liều**" act as subheadings inside a section.
LABEL_PATTERN = re.compile(r"^(?:\*\*|__)([^*_]{2,80}?):?(?:\*\*|__):?$")

# Bold labels that hold their own topic and must be found on their own.
PROMOTED_LABELS = {
    "quá liều": "Quá liều",
    "quá liều và xử trí": "Quá liều",
    "xử trí quá liều": "Quá liều",
}

# Coarse to fine. Each pattern splits after the delimiter, so no
# punctuation is lost.
SPLIT_PATTERNS = (
    r"(?<=\n\n)",
    r"(?<=\n)",
    r"(?<=[.!?] )",
    r"(?<=; )",
    r"(?<=, )",
    r"(?<= )",
)


def extract_drug_name(text: str) -> str:
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else "Unknown"


def split_by_sections(text: str) -> list[tuple[str, str]]:
    """Return (section name, content) pairs in document order."""
    sections = []
    name = None
    lines = []

    def flush():
        content = "\n".join(lines).strip()
        if name and name not in SKIP_SECTIONS and content:
            sections.append((name, content))

    for line in text.splitlines():
        heading = HEADING_PATTERN.match(line)
        label = LABEL_PATTERN.match(line.strip())
        new_name = None

        if heading:
            # "# Drug name" starts the page and holds no section itself.
            new_name = heading.group(2) if len(heading.group(1)) > 1 else ""
        elif label and name:
            new_name = PROMOTED_LABELS.get(label.group(1).strip().casefold())

        if new_name is None:
            lines.append(line)
            continue

        flush()
        name, lines = new_name, []

    flush()
    return sections


def drop_wrong_ingredient(
    sections: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Remove the default ingredient unless the drug's summary confirms it."""
    summary = " ".join(
        content for name, content in sections if name == SUMMARY_SECTION
    )

    if DEFAULT_INGREDIENT in summary.casefold():
        return sections

    return [
        (name, content)
        for name, content in sections
        if DEFAULT_INGREDIENT not in name.casefold()
        and not (
            name == INGREDIENT_SECTION
            and DEFAULT_INGREDIENT in content.casefold()
        )
    ]


def split_text(text: str, limit: int = CHUNK_SIZE) -> list[str]:
    """Split text into chunks of at most `limit` characters."""

    def pieces(part: str, level: int) -> list[str]:
        if len(part) <= limit:
            return [part]

        if level == len(SPLIT_PATTERNS):
            return [
                part[i:i + limit] for i in range(0, len(part), limit)
            ]

        return [
            piece
            for item in re.split(SPLIT_PATTERNS[level], part)
            if item
            for piece in pieces(item, level + 1)
        ]

    chunks = []
    current = ""

    for piece in pieces(text, 0):
        if current and len(current) + len(piece) > limit:
            chunks.append(current)
            current = ""
        current += piece

    chunks.append(current)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def build_chunks(text: str, drug_id: str, source_url: str) -> list[dict]:
    drug_name = extract_drug_name(text)
    results = []
    seen_contents = set()
    next_index = {}

    for section, content in drop_wrong_ingredient(split_by_sections(text)):
        for part in split_text(content):
            # Pages often repeat a long text under a second heading, such as
            # "Chỉ định" and "Công dụng ...". Keep the first copy only.
            if len(part) >= DEDUPLICATE_MIN_LENGTH:
                if part in seen_contents:
                    continue
                seen_contents.add(part)

            # Repeated section names continue counting, so that
            # (drug_id, section, chunk_index) stays unique.
            chunk_index = next_index.get(section, 0)
            next_index[section] = chunk_index + 1

            results.append(
                {
                    "text": (
                        f"Thuốc: {drug_name}\nPhần: {section}\n\n{part}"
                    ),
                    "metadata": {
                        "drug_id": drug_id,
                        "drug_name": drug_name,
                        "section": section,
                        "source_url": source_url,
                        "chunk_index": chunk_index,
                    },
                }
            )

    return results


def main():
    url_by_id = {drug_id_from_url(url): url for url in load_urls()}
    files = sorted(PROCESSED_DIR.glob("*.md"))
    all_chunks = []

    for path in files:
        chunks = build_chunks(
            text=path.read_text(encoding="utf-8"),
            drug_id=path.stem,
            source_url=url_by_id[path.stem],
        )

        if not chunks:
            print(f"WARNING: no content in {path.name}")

        all_chunks.extend(chunks)

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with CHUNKS_FILE.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Documents: {len(files)}")
    print(f"Chunks:    {len(all_chunks)}")
    print(f"Output:    {CHUNKS_FILE}")


if __name__ == "__main__":
    main()
