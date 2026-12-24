"""Answer greetings and thanks without searching the drug documents.

Only a message that is nothing but small talk matches, so "Xin chào, Nexium
trị bệnh gì?" is still treated as a question.
"""

import re

from src.retrieval.drug_catalog import strip_accents

HELP_TEXT = (
    "Mình tra cứu thông tin thuốc trong tài liệu, ví dụ:\n\n"
    "- Công dụng, liều dùng, tác dụng phụ, chống chỉ định của một thuốc\n"
    "- Hai thuốc có dùng chung được không\n"
    "- Thuốc nào chứa một hoạt chất hoặc điều trị một bệnh\n\n"
    "Bạn hãy nhập tên thuốc và điều cần biết, ví dụ: "
    "\"Nexium 10mg uống thế nào?\""
)

_FILLER = (
    r"(?:ban|ad|admin|bot|hmka|oi|a|nhe|nha|nhieu|rat|em|anh|chi|minh|toi|"
    r"tro ly|bac si|duoc si)"
)
_REPLIES = (
    (
        r"(?:xin )?chao(?: buoi (?:sang|trua|chieu|toi))?|hello|hi|alo|hey",
        f"Chào bạn! {HELP_TEXT}",
    ),
    (
        r"(?:xin )?(?:cam on|cam ta)|thanks?|thank you|tks",
        "Không có gì! Bạn cần tra cứu thuốc nào nữa thì cứ hỏi nhé.",
    ),
    (
        r"tam biet|bye(?: bye)?|goodbye|hen gap lai",
        "Tạm biệt bạn, chúc bạn nhiều sức khoẻ!",
    ),
    (
        r"(?:co the |biet )?(?:lam|giup|ho tro|tra loi)(?: duoc)?"
        r"(?: (?:minh|toi|em))?(?: duoc)?(?: nhung)? gi"
        r"|la ai|la gi|help|huong dan(?: su dung)?|dung the nao",
        HELP_TEXT,
    ),
)


def reply_to_small_talk(query: str) -> str | None:
    text = re.sub(r"[^\w\s]|_", " ", strip_accents(query))
    text = re.sub(r"\s+", " ", text).strip()

    for pattern, reply in _REPLIES:
        if re.fullmatch(
            rf"(?:{_FILLER} )*(?:{pattern})(?: {_FILLER})*", text
        ):
            return reply

    return None
