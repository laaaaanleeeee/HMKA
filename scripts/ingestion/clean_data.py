"""Convert raw scraped Markdown into clean text files."""

import re

from common import PROCESSED_DIR, RAW_DIR

# Everything from the first of these headings onwards is page furniture.
STOP_SECTIONS = (
    "Hỗ trợ khách hàng",
    "Sản phẩm cùng hoạt chất",
    "Thuốc liên quan",
    "Chọn hình thức liên hệ",
    "Gửi đơn thuốc",
    "Bình luận",
)

REMOVE_EXACT_LINES = {
    "Tư vấn mua hàng",
    "Gửi đơn thuốc",
    "Sản xuất",
    "Đăng ký",
    "Đã được kiểm duyệt",
}

STOP_PATTERN = re.compile(
    rf"^#+\s+(?:{'|'.join(map(re.escape, STOP_SECTIONS))})(?:\s*\(\d+\))?\s*$",
    re.MULTILINE,
)

IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\([^)]*\)")

# The label may span lines; the URL may be followed by a quoted title.
LINK_PATTERN = re.compile(r"\[([^\[\]]*)\]\((?:https?:|/|tel:|#)[^)]*\)")

LINE_BREAK_PATTERN = re.compile(r"\\?<br\s*/?>", re.IGNORECASE)

# Only real HTML tags. Medical text is full of comparisons such as
# "ClCr <50ml/phút ... >30", which must never be treated as a tag.
HTML_TAG_PATTERN = re.compile(
    r"</?(?:a|b|i|u|p|s|em|strong|span|div|font|sup|sub|small|center|ul|ol|li"
    r"|table|thead|tbody|tr|td|th|h[1-6]|img|hr)(?:\s+[a-z-]+=[^<>]*)?\s*/?>",
    re.IGNORECASE,
)


def clean_markdown(text: str) -> str:
    stop = STOP_PATTERN.search(text)
    if stop:
        text = text[:stop.start()]

    text = IMAGE_PATTERN.sub("", text)
    text = LINK_PATTERN.sub(
        lambda match: re.sub(r"\\?\s*\n\s*\\?", " ", match.group(1)),
        text,
    )
    text = LINE_BREAK_PATTERN.sub(" ", text)
    text = HTML_TAG_PATTERN.sub("", text)
    text = text.replace("\\", "")

    lines = [
        re.sub(r"[ \t\u00a0]+", " ", line).strip()
        for line in text.splitlines()
    ]
    lines = [line for line in lines if line not in REMOVE_EXACT_LINES]

    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(RAW_DIR.glob("*.md"))

    for path in raw_files:
        (PROCESSED_DIR / path.name).write_text(
            clean_markdown(path.read_text(encoding="utf-8")),
            encoding="utf-8",
        )

    print(f"Cleaned {len(raw_files)} files -> {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
