import numpy as np

from chunk_data import CHUNK_SIZE, build_chunks, split_text
from clean_data import clean_markdown
from common import drug_id_from_url
from src.retrieval.vector_store import ChromaVectorStore


def test_cleaning_keeps_medical_comparisons():
    text = "ClCr <50ml/phút giảm liều, nếu >30 giữ liều (< 1/10, > 1/100)"
    assert clean_markdown(text) == text


def test_cleaning_removes_markup_and_page_footer():
    raw = (
        "![ảnh](https://x/a.jpg)\n## Chỉ định\n"
        "[Perindopril\\<br>Chính](https://x/p.aspx \"title\") <b>4mg</b>\n"
        "### Bình luận (0)\nrác"
    )
    assert clean_markdown(raw) == "## Chỉ định\nPerindopril Chính 4mg"


def test_split_text_loses_nothing():
    text = "Người lớn: 5mg; trẻ em: 1mg. Không quá 10mg. " * 60
    chunks = split_text(text)

    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_chunks_have_unique_ids_and_separate_overdose():
    text = (
        "# Thuốc A\n## Liều dùng\n### Người lớn\n5mg\n"
        "**Quá liều**\nGọi cấp cứu\n## Tác dụng phụ\n### Người lớn\nNôn"
    )
    metadatas = [
        chunk["metadata"] for chunk in build_chunks(text, "drug_1", "url")
    ]
    ids = [(item["section"], item["chunk_index"]) for item in metadatas]

    assert ids == [("Người lớn", 0), ("Quá liều", 0), ("Người lớn", 1)]


def test_drug_id_comes_from_url():
    url = "https://thuocbietduoc.com.vn/thuoc-55052/beatil-4mg5mg.aspx"
    assert drug_id_from_url(url) == "drug_55052"
    assert drug_id_from_url("https://thuocbietduoc.com.vn/thuoc/x") is None


def test_vector_store_reset_removes_old_documents(tmp_path):
    store = ChromaVectorStore(persist_directory=str(tmp_path))

    for text in ("cũ", "mới"):
        store.reset()
        store.add(
            ids=["chunk_0"],
            documents=[text],
            metadatas=[{"drug_id": "drug_1"}],
            embeddings=np.eye(1, 3),
        )

    assert store.collection.get()["documents"] == ["mới"]


def test_wrong_default_ingredient_of_the_website_is_dropped():
    page = (
        "# {name}\n## Thông tin nhanh\nThành phần {summary}\n"
        "## Thành phần hoạt chất\n| Abacavir | - |\n"
        "## Tương tác thuốc\nThận trọng khi dùng với abacavir.\n"
        "### Thông tin về hoạt chất: Abacavir\nThuốc này chứa Abacavir."
    )

    def sections(name, summary):
        text = page.format(name=name, summary=summary)
        return [
            chunk["metadata"]["section"]
            for chunk in build_chunks(text, "drug_1", "url")
        ]

    assert sections("Piascledine", "dầu quả bơ") == [
        "Thông tin nhanh",
        "Tương tác thuốc",
    ]
    # A drug that really contains it keeps everything.
    assert len(sections("Ziagen", "Abacavir 300mg")) == 4
