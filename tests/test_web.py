"""Check the chat page in a real browser. Skipped if there is none."""

from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

WEB_DIR = Path(__file__).resolve().parents[1] / "src" / "web"
TABLE = (
    "## So sánh\n\n"
    "| Nội dung | Arcoxia | Mobic |\n"
    "|---|:---:|---|\n"
    "| **Liều** | 90 mg<br>ngày 1 lần | <img src=x onerror=alert(1)> |\n"
    "| Ghi chú | a \\| b |\n\n"
    "Hỏi bác sĩ trước khi dùng."
)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        for channel in (None, "msedge", "chrome"):
            try:
                browser = playwright.chromium.launch(channel=channel)
                break
            except sync_api.Error:
                continue
        else:
            pytest.skip("No browser is installed.")
        yield browser
        browser.close()


@pytest.fixture
def ask(browser):
    """Return a function that shows an answer and gives back the page."""
    pages = []

    def show(answer, width=1200):
        page = browser.new_page(viewport={"width": width, "height": 800})
        pages.append(page)

        def serve(route):
            path = route.request.url.split("hmka.test/", 1)[1]
            if path.startswith("api/"):
                route.fulfill(
                    json={
                        "conversation_id": "1",
                        "answer": answer,
                        "sources": [],
                    }
                )
            else:
                route.fulfill(path=WEB_DIR / (path or "index.html"))

        page.route("http://hmka.test/**", serve)
        page.goto("http://hmka.test/")
        page.fill("#question", "So sánh Arcoxia và Mobic")
        page.press("#question", "Enter")
        page.wait_for_selector(".answer")
        return page

    yield show
    for page in pages:
        page.close()


def test_table_is_rendered_safely(ask):
    page = ask(TABLE)
    cells = page.locator(".answer td").all_inner_texts()

    assert page.locator(".answer th").all_inner_texts() == [
        "Nội dung",
        "Arcoxia",
        "Mobic",
    ]
    assert cells == [
        "Liều",
        "90 mg\nngày 1 lần",
        "<img src=x onerror=alert(1)>",
        "Ghi chú",
        "a | b",
        "",
    ]
    assert page.locator(".answer img").count() == 0
    assert page.locator(".answer > p").inner_text() == (
        "Hỏi bác sĩ trước khi dùng."
    )


def test_wide_table_does_not_widen_the_page_on_a_phone(ask):
    page = ask(TABLE, width=375)

    assert page.evaluate(
        "document.documentElement.scrollWidth <= window.innerWidth"
    )


def test_text_with_a_vertical_bar_is_not_a_table(ask):
    page = ask("Liều 5 | 10 mg\nmỗi ngày\n\n- a\n- b")

    assert page.locator(".answer table").count() == 0
    assert page.locator(".answer li").count() == 2


@pytest.mark.parametrize("width", [375, 1200])
def test_words_in_a_table_are_not_broken(ask, width):
    long_text = "Điều trị viêm xương khớp cấp và mạn tính. " * 8
    page = ask(
        "| Nội dung | A | B |\n|---|---|---|\n"
        f"| **Chỉ định** | {long_text} | {long_text} |",
        width=width,
    )
    label = page.locator(".answer td strong").first

    # On one line, the label is no higher than a single row of text.
    assert label.evaluate("node => node.getClientRects().length") == 1
