import pytest

from src.rag.small_talk import reply_to_small_talk


@pytest.mark.parametrize(
    ("query", "part"),
    [
        ("Xin chào", "Chào bạn"),
        ("chào bạn!", "Chào bạn"),
        ("hello", "Chào bạn"),
        ("Cảm ơn bạn nhiều nhé", "Không có gì"),
        ("cam on", "Không có gì"),
        ("Tạm biệt", "Tạm biệt"),
        ("Bạn làm được những gì?", "Mình tra cứu thông tin thuốc"),
        ("Bạn là ai?", "Mình tra cứu thông tin thuốc"),
        ("bạn có thể giúp gì cho", None),
    ],
)
def test_small_talk(query, part):
    reply = reply_to_small_talk(query)
    assert reply is None if part is None else part in reply


@pytest.mark.parametrize(
    "query",
    [
        "Xin chào, Nexium trị bệnh gì?",
        "Chào bạn, tôi bị khó thở",
        "Cảm ơn, còn tác dụng phụ thì sao?",
        "Nexium là gì?",
        "Thuốc này dùng thế nào?",
        "Tôi muốn chết",
        "ho",
    ],
)
def test_questions_are_not_small_talk(query):
    assert reply_to_small_talk(query) is None
