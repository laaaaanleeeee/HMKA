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
    "medrol": ("Medrol 4mg", "Methylprednisolone"),
    "solumedrol": ("Solu-Medrol 125mg", "Methylprednisolone"),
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
        # A brand and another substance: the question is about both.
        ("Arcoxia có tương tác với amlodipine không?", {"arcoxia", "amlor"}),
        # A brand and its own ingredient: only the brand is meant.
        ("Arcoxia (etoricoxib) là gì?", {"arcoxia"}),
        ("Medsolu 16 mg methylprednisolone", {"medsolu16"}),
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


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("No-spa bà bầu uống được không?", [["nospa"]]),
        ("Solu-Medrol dùng thế nào?", [["solumedrol"]]),
        ("Medrol dùng thế nào?", [["medrol"]]),
        ("Medrol và Solu-Medrol khác gì?", [["medrol"], ["solumedrol"]]),
    ],
)
def test_one_name_is_not_taken_for_two_drugs(catalog, query, expected):
    assert sorted(map(sorted, catalog.match(query).groups)) == expected


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("arcoxai", ["Arcoxia"]),  # swapped letters
        ("telfadim", ["Telfadin"]),
        ("amlodipon", ["Amlodipin"]),
        ("panadol", []),  # a real drug that is not in the data
        ("zzzzzz", []),
    ],
)
def test_suggests_names_with_a_typing_mistake(catalog, word, expected):
    assert catalog.suggest(word) == expected


def test_composition_lists_every_ingredient_with_its_amount():
    catalog = DrugCatalog(
        documents=[
            "| Tên hoạt chất | Hàm lượng |\n| --- | --- |\n"
            "| Enalapril Chính | 10mg |\n| Hydrochlorothiazide | - |"
        ],
        metadatas=[
            {
                "drug_id": "ebitac",
                "drug_name": "Ebitac 25",
                "section": "Thành phần hoạt chất",
            }
        ],
    )
    assert catalog.compositions["ebitac"] == [
        "Enalapril (10mg)",
        "Hydrochlorothiazide",
    ]


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("Thành phần\n\nDầu quả bơ và dầu đậu nành", []),
        ("Thành phần\n\nAbacavir sulfate 300mg", ["Abacavir"]),
    ],
)
def test_wrong_default_ingredient_of_the_website_is_ignored(summary, expected):
    sections = {
        "Thành phần hoạt chất": "| Tên hoạt chất | Hàm lượng |\n| Abacavir | - |",
        "Thông tin nhanh": summary,
    }
    catalog = DrugCatalog(
        documents=list(sections.values()),
        metadatas=[
            {"drug_id": "x", "drug_name": "Piascledine", "section": section}
            for section in sections
        ],
    )
    assert catalog.compositions.get("x", []) == expected
    assert bool(catalog.match("Thuốc nào chứa abacavir?").groups) is bool(
        expected
    )
