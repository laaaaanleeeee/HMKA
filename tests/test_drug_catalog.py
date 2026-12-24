import pytest

from src.retrieval.drug_catalog import DrugCatalog

DRUGS = {
    "arcoxia": ("Arcoxia 90mg Frosst Iberica", "Etoricoxib"),
    "medsolu4": ("Medsolu 4 mg", "Methylprednisolone"),
    "medsolu16": ("Medsolu 16 mg", "Methylprednisolone"),
    "nospa": ("No-spa 40mg Sanofi", "Drotaverine"),
    "abextra": ("AB Extra Bone-Care", "Vitamin C"),
    "kali": ("Kali Clorid 500mg Nadyphar", "Kali chloride"),
    "telfadin": ("Danapha-Telfadin 60mg", "Fexofenadine"),
    "sulpirid": ("Sulpirid 50mg Danapha", "Sulpiride"),
    "alverin": ("Alverin citrat 40mg Danapha", "Alverine"),
    "amlor": ("Amlor 5mg Pfizer", "Amlodipine"),
}


@pytest.fixture(scope="module")
def catalog():
    return DrugCatalog(
        documents=[
            f"| Tên hoạt chất | Hàm lượng |\n| {ingredient} Chính | 1mg |"
            for _, ingredient in DRUGS.values()
        ],
        metadatas=[
            {
                "drug_id": drug_id,
                "drug_name": name,
                "section": "Thành phần hoạt chất",
            }
            for drug_id, (name, _) in DRUGS.items()
        ],
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Arcoxia chữa bệnh gì?", {"arcoxia"}),
        ("arcoxia 90 co tac dung gi", {"arcoxia"}),
        ("Etoricoxib là gì?", {"arcoxia"}),
        ("Amlodipin là gì?", {"amlor"}),
        ("Medsolu dùng thế nào?", {"medsolu4", "medsolu16"}),
        ("Medsolu 16 mg dùng thế nào?", {"medsolu16"}),
        ("no spa uống khi nào", {"nospa"}),
        ("Nospa uống khi nào", {"nospa"}),
        ("Telfadin là gì?", {"telfadin"}),
        # The question is about the brand, not about the other substance.
        ("Arcoxia có tương tác với amlodipine không?", {"arcoxia"}),
    ],
)
def test_finds_named_drug(catalog, query, expected):
    assert catalog.match(query).drug_ids == expected


@pytest.mark.parametrize(
    "query",
    [
        "Panadol Extra uống mấy viên?",  # not AB Extra Bone-Care
        "Natri clorid là gì?",  # not Kali Clorid
        "Thuốc của Danapha",  # a manufacturer, not Danapha-Telfadin
        "Arcoxai là gì?",  # misspelt: never guess a similar name
        "Bị đau đầu thì uống gì?",
    ],
)
def test_never_guesses_a_drug(catalog, query):
    assert catalog.match(query).drug_ids == set()


def test_reports_unknown_names_but_not_vietnamese_words(catalog):
    assert catalog.match("Thuốc Panadol là gì?").unknown_words == ["panadol"]
    assert catalog.match("Trẻ bị sốt uống thuốc gì?").unknown_words == []


def test_separates_two_named_drugs(catalog):
    groups = catalog.match("Arcoxia và Amlor dùng chung được không?").groups
    assert sorted(map(sorted, groups)) == [["amlor"], ["arcoxia"]]
