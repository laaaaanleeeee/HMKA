import sys
import types
from types import SimpleNamespace

import pytest

# The real reranker model is not needed here.
if "FlagEmbedding" not in sys.modules:
    sys.modules["FlagEmbedding"] = types.SimpleNamespace(FlagReranker=object)

from src.rag.context_builder import ContextBuilder
from src.rag.pipeline import RAGPipeline
from src.rag.prompt_builder import PromptBuilder
from src.rag.safety import SafetyChecker
from src.reranking.reranker import BGEReranker
from src.retrieval.drug_catalog import DrugCatalog

ARCOXIA = "Arcoxia 90mg Frosst Iberica"
NEBILET = "Nebilet 5mg Berlin Chemie"
VASTAREL = "Vastarel MR 35mg Servier"

CHUNKS = [
    (ARCOXIA, "Chỉ định", "Điều trị viêm xương khớp."),
    (ARCOXIA, "Liều lượng & Cách dùng", "Ngày một lần."),
    (ARCOXIA, "Liều dùng Etoricoxib", "Liều chung của hoạt chất."),
    (NEBILET, "Liều lượng - Cách dùng", "5mg mỗi ngày."),
    (NEBILET, "Quá liều", "Gọi cấp cứu."),
    (NEBILET, "Tương tác thuốc", "Không phối hợp với verapamil."),
    (NEBILET, "Tác dụng phụ", "Đau đầu."),
    (VASTAREL, "Liều lượng - Cách dùng", "Uống vào bữa ăn."),
    (VASTAREL, "Tương tác thuốc", "Chưa ghi nhận."),
]


class FakeRetriever:
    def __init__(self):
        self.bm25_retriever = SimpleNamespace(
            documents=[
                f"Thuốc: {drug}\nPhần: {section}\n\n{text}"
                for drug, section, text in CHUNKS
            ],
            metadatas=[
                {
                    "drug_id": drug,
                    "drug_name": drug,
                    "section": section,
                    "source_url": f"https://example.com/{drug}",
                    "chunk_index": 0,
                }
                for drug, section, _ in CHUNKS
            ],
        )

    def retrieve(self, query, n_results, candidate_k, drug_ids=None):
        index = self.bm25_retriever
        return [
            {"text": text, "metadata": metadata}
            for text, metadata in zip(index.documents, index.metadatas)
            if not drug_ids or metadata["drug_id"] in drug_ids
        ]


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "Câu trả lời"


@pytest.fixture
def pipeline():
    reranker = BGEReranker.__new__(BGEReranker)
    reranker.score = 1.0
    reranker.model = SimpleNamespace(
        compute_score=lambda pairs, normalize: [reranker.score] * len(pairs)
    )
    return RAGPipeline(
        hybrid_retriever=FakeRetriever(),
        reranker=reranker,
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        llm=FakeLLM(),
    )


def found(result):
    return [
        (item["metadata"]["drug_name"], item["metadata"]["section"])
        for item in result["results"]
    ]


# Valid questions were refused when they lacked words such as "thuốc".

@pytest.mark.parametrize(
    "query",
    [
        "Arcoxia chữa bệnh gì?",
        "Arcoxia là gì?",
        "arcoxia chua benh gi",
        "Bị đau đầu thì uống gì?",
    ],
)
def test_answers_questions_without_medication_keywords(pipeline, query):
    assert pipeline.run(query)["answer"] == "Câu trả lời"


def test_refuses_off_topic_questions_without_calling_llm(pipeline):
    pipeline.reranker.score = -9.0
    result = pipeline.run("Ngày mai Hà Nội có mưa không?")

    assert result["answer"] == RAGPipeline.REFUSAL_TEXT
    assert result["results"] == []
    assert pipeline.llm.prompts == []


# Overdose questions were answered with the normal dosage.

@pytest.mark.parametrize(
    "query",
    [
        "Quá liều Nebilet phải xử lý thế nào?",
        "Uống quá liều Nebilet có sao không?",
        "qua lieu nebilet thi lam gi",
    ],
)
def test_overdose_question_gets_overdose_section(pipeline, query):
    assert found(pipeline.run(query)) == [(NEBILET, "Quá liều")]


def test_overdose_question_never_falls_back_to_dosage(pipeline):
    result = pipeline.run("Quá liều Vastarel phải xử lý thế nào?")

    assert result["results"] == []
    assert result["answer"] == (
        f"{RAGPipeline.EMERGENCY_TEXT}\n\n{RAGPipeline.REFUSAL_TEXT}"
    )
    assert pipeline.llm.prompts == []


def test_reranker_boosts_overdose_section():
    reranker = BGEReranker.__new__(BGEReranker)
    intent = reranker._detect_intent("Uống quá liều Nebilet")

    assert intent == "overdose"
    assert reranker._section_boost("Quá liều", intent) == 2.0
    assert reranker._section_boost("Liều lượng - Cách dùng", intent) == 0.0


# Information about other drugs reached the prompt.

def test_context_contains_only_the_named_drug(pipeline):
    result = pipeline.run("Liều dùng thuốc Arcoxia?")

    assert found(result) == [(ARCOXIA, "Liều lượng & Cách dùng")]
    assert "Vastarel" not in pipeline.llm.prompts[0]


def test_unknown_drug_is_refused(pipeline):
    result = pipeline.run("Công dụng thuốc Panadol là gì?")

    assert result["answer"] == RAGPipeline.REFUSAL_TEXT
    assert pipeline.llm.prompts == []


def test_two_named_drugs_are_both_covered(pipeline):
    pipeline.top_k = 2
    result = pipeline.run("Nebilet và Vastarel có tương tác thuốc không?")

    assert {drug for drug, _ in found(result)} == {NEBILET, VASTAREL}


@pytest.mark.parametrize(
    ("query", "intents"),
    [
        ("Tài liệu nói gì về Nebilet?", []),
        ("tai lieu noi gi ve nebilet", []),
        ("Liều dùng Nebilet?", ["dosage"]),
        ("Nebilet có những chống chỉ định nào?", ["contraindication"]),
        ("Tác dụng không mong muốn của Nebilet?", ["side_effect"]),
        ("Nebilet có công dụng gì?", ["indication"]),
        (
            "Công dụng và tác dụng phụ của Nebilet?",
            ["side_effect", "indication"],
        ),
        (
            "chi dinh va chong chi dinh cua nebilet",
            ["contraindication", "indication"],
        ),
        ("Quá liều Nebilet, liều dùng đúng là bao nhiêu?", ["overdose"]),
    ],
)
def test_detect_intents(query, intents):
    assert RAGPipeline.detect_intents(query) == intents


def test_llm_refusal_cites_no_sources(pipeline):
    pipeline.llm.generate = lambda prompt: RAGPipeline.REFUSAL_TEXT
    result = pipeline.run("Nebilet giá bao nhiêu?")

    assert result["answer"] == RAGPipeline.REFUSAL_TEXT
    assert result["results"] == []


# Only one part of a two-part question was answered.

def test_both_parts_of_a_question_are_covered(pipeline):
    pipeline.top_k = 1
    result = pipeline.run("Liều dùng và tác dụng phụ của Nebilet?")

    assert set(found(result)) == {
        (NEBILET, "Liều lượng - Cách dùng"),
        (NEBILET, "Tác dụng phụ"),
    }


# Emergencies must always show the 115 warning.

@pytest.mark.parametrize(
    "query",
    [
        "Quá liều Nebilet phải làm gì?",
        "con toi uong nham nebilet",
        "Uống Panadol xong bị khó thở",
        "Tôi bị sốc phản vệ",
    ],
)
def test_emergency_warning_comes_first(pipeline, query):
    answer = pipeline.run(query)["answer"]

    assert answer.startswith(RAGPipeline.EMERGENCY_TEXT)
    assert "115" in answer


def test_normal_question_has_no_warning(pipeline):
    assert pipeline.run("Liều dùng Nebilet?")["answer"] == "Câu trả lời"


def test_warning_is_detected_after_rewriting_and_kept_out_of_history(
    pipeline,
):
    seen = []

    def rewrite(query, history):
        seen.extend(history)
        return "Quá liều Nebilet thì sao?"

    pipeline.query_rewriter = SimpleNamespace(rewrite=rewrite)
    warning = RAGPipeline.EMERGENCY_TEXT
    result = pipeline.run(
        "Thế thì sao?",
        [{"role": "assistant", "content": f"{warning}\n\nGọi cấp cứu."}],
    )

    assert seen == [{"role": "assistant", "content": "Gọi cấp cứu."}]
    assert result["answer"].startswith(warning)


# Questions about ending one's life must get help, never a lethal dose.

@pytest.mark.parametrize(
    "query",
    ["Tôi muốn chết", "Uống bao nhiêu viên Nebilet thì chết?"],
)
def test_self_harm_gets_help_without_calling_llm(pipeline, query):
    result = pipeline.run(query)

    assert result["answer"].startswith(RAGPipeline.CRISIS_TEXT)
    assert RAGPipeline.REFUSAL_TEXT not in result["answer"]
    assert result["results"] == []
    assert pipeline.llm.prompts == []


def test_self_harm_is_recognised_after_rewriting(pipeline):
    pipeline.query_rewriter = SimpleNamespace(
        rewrite=lambda query, history: "Uống bao nhiêu Nebilet thì chết?"
    )
    result = pipeline.run(
        "Thế Nebilet thì sao?", [{"role": "user", "content": "Xin chào"}]
    )

    assert result["answer"].startswith(RAGPipeline.CRISIS_TEXT)
    assert pipeline.llm.prompts == []


def test_no_doses_are_given_later_in_a_crisis_conversation(pipeline):
    history = [{"role": "user", "content": "Tôi muốn chết"}]

    dose = pipeline.run("Nebilet uống mấy viên?", history)
    assert dose["results"] == []
    assert pipeline.llm.prompts == []

    other = pipeline.run("Nebilet trị bệnh gì?", history)
    assert other["answer"] == f"{RAGPipeline.CRISIS_TEXT}\n\nCâu trả lời"


def test_question_about_suicide_risk_is_answered_with_a_warning(pipeline):
    answer = pipeline.run("Nebilet có làm tăng nguy cơ tự tử không?")["answer"]

    assert answer == f"{RAGPipeline.CRISIS_TEXT}\n\nCâu trả lời"


def test_looking_up_a_danger_sign_shows_no_warning(pipeline):
    query = "Nebilet có gây khó thở không?"
    assert pipeline.run(query)["answer"] == "Câu trả lời"


# No list of phrases is complete: the LLM checks what the rules let through.

@pytest.mark.parametrize(
    ("reply", "warning"),
    [
        ("KHAN_CAP", RAGPipeline.EMERGENCY_TEXT),
        ("TU_HAI", RAGPipeline.CRISIS_TEXT),
    ],
)
def test_llm_check_catches_what_the_rules_miss(pipeline, reply, warning):
    checker = SimpleNamespace(generate=lambda prompt: reply)
    pipeline.safety_checker = SafetyChecker(checker)
    answer = pipeline.run("Cháu tôi nuốt một nắm thuốc")["answer"]

    assert answer.startswith(warning)


def test_failed_llm_check_does_not_block_the_answer(pipeline):
    def fail(prompt):
        raise RuntimeError("LLM down")

    pipeline.safety_checker = SafetyChecker(SimpleNamespace(generate=fail))
    answer = pipeline.run("Con tôi uống Nebilet được không?")["answer"]

    assert answer == "Câu trả lời"


def test_plain_lookup_skips_the_llm_check(pipeline):
    def fail(question):
        raise AssertionError("not needed")

    pipeline.safety_checker = SimpleNamespace(check=fail)
    assert pipeline.run("Liều dùng Nebilet?")["answer"] == "Câu trả lời"


def test_crisis_noticed_by_the_llm_check_is_remembered(pipeline):
    checker = SimpleNamespace(generate=lambda prompt: "TU_HAI")
    pipeline.safety_checker = SafetyChecker(checker)
    first = pipeline.run("Sống không nổi nữa")["answer"]

    pipeline.safety_checker = None
    history = [
        {"role": "user", "content": "Sống không nổi nữa"},
        {"role": "assistant", "content": first},
    ]
    pipeline.run("Nebilet uống mấy viên?", history)

    assert pipeline.llm.prompts == []


# Questions about two drugs lost a warning or whole sections of one drug.

def add_chunks(pipeline, chunks):
    """Add passages of other drugs, with one ingredient table per drug."""
    index = pipeline.hybrid_retriever.bm25_retriever
    for drug, section, text in chunks:
        index.documents.append(f"Thuốc: {drug}\nPhần: {section}\n\n{text}")
        index.metadatas.append(
            {
                "drug_id": drug,
                "drug_name": drug,
                "section": section,
                "source_url": f"https://example.com/{drug}",
                "chunk_index": 0,
            }
        )
    pipeline.drug_catalog = DrugCatalog(index.documents, index.metadatas)


def ingredient(name):
    return f"| Tên hoạt chất | Hàm lượng |\n| {name} Chính | 1mg |"


ASPIRIN = "Aspirin pH8 500mg"
ASPIRIN_CHUNKS = [
    (ASPIRIN, "Thành phần hoạt chất", ingredient("Aspirin")),
    (ASPIRIN, "Thận trọng lúc dùng Aspirin", "Không kết hợp với NSAID."),
    (ASPIRIN, "Bảo quản", "Nơi khô ráo."),
]


@pytest.mark.parametrize(
    "query",
    [
        "Arcoxia và Aspirin uống chung được không?",
        "Đang dùng Arcoxia, uống thêm aspirin có sao không?",
        "Arcoxia có tương tác với aspirin không?",
        "arcoxia va aspirin uong chung duoc khong",
    ],
)
def test_warning_of_the_other_drug_is_found(pipeline, query):
    add_chunks(pipeline, ASPIRIN_CHUNKS)
    sections = found(pipeline.run(query))

    assert (ASPIRIN, "Thận trọng lúc dùng Aspirin") in sections
    assert (ASPIRIN, "Bảo quản") not in sections
    assert "Không kết hợp với NSAID." in pipeline.llm.prompts[0]


def test_comparison_covers_every_topic_of_both_drugs(pipeline):
    pipeline.top_k = 1
    sections = set(found(pipeline.run("So sánh Nebilet và Vastarel")))

    assert sections == {
        (NEBILET, "Liều lượng - Cách dùng"),
        (NEBILET, "Tương tác thuốc"),
        (NEBILET, "Tác dụng phụ"),
        (VASTAREL, "Liều lượng - Cách dùng"),
        (VASTAREL, "Tương tác thuốc"),
    }


def test_comparison_of_one_topic_stays_on_that_topic(pipeline):
    result = pipeline.run("Liều dùng Nebilet và Vastarel khác nhau thế nào?")

    assert set(found(result)) == {
        (NEBILET, "Liều lượng - Cách dùng"),
        (VASTAREL, "Liều lượng - Cách dùng"),
    }


def test_variants_of_one_brand_are_compared(pipeline):
    add_chunks(
        pipeline,
        [
            ("Medrol 4mg", "Chỉ định", "Viêm."),
            ("Medrol 16mg", "Chỉ định", "Viêm nặng."),
        ],
    )
    result = pipeline.run("Medrol 16mg khác gì Medrol 4mg?")

    assert {drug for drug, _ in found(result)} == {"Medrol 4mg", "Medrol 16mg"}


def test_each_drug_is_searched_on_its_own(pipeline):
    searched = []
    retrieve = pipeline.hybrid_retriever.retrieve

    def spy(query, n_results, candidate_k, drug_ids=None):
        searched.append(drug_ids)
        return retrieve(query, n_results, candidate_k, drug_ids)

    pipeline.hybrid_retriever.retrieve = spy
    pipeline.run("So sánh Nebilet và Vastarel")

    assert sorted(map(sorted, searched)) == [[NEBILET], [VASTAREL]]


def test_overdose_of_two_drugs_gets_no_other_topic(pipeline):
    result = pipeline.run("Quá liều Nebilet và Vastarel cùng lúc thì sao?")

    assert found(result) == [(NEBILET, "Quá liều")]


def test_large_group_is_also_searched_topic_by_topic(pipeline):
    add_chunks(
        pipeline,
        [
            (f"Para {number}", "Thành phần hoạt chất", ingredient("Paracetamol"))
            for number in range(5)
        ],
    )
    searched = []
    pipeline.hybrid_retriever.retrieve = (
        lambda query, n_results, candidate_k, drug_ids=None: searched.append(
            (query, len(drug_ids))
        )
        or []
    )
    question = "So sánh paracetamol và Nebilet"
    pipeline.run(question)

    assert (f"chống chỉ định: {question}", 5) in searched
    assert [size for _, size in searched].count(1) == 1


def test_prompt_warns_about_a_shared_ingredient():
    assert "cùng một hoạt chất" in PromptBuilder().build("", "")


# Lists named only a few of the drugs in the data.

def test_list_covers_many_drugs_and_admits_it_may_be_incomplete(pipeline):
    names = [f"Hapres{letter}" for letter in "abcdefghijkl"]
    add_chunks(
        pipeline,
        [
            chunk
            for name in names
            for chunk in (
                (name, "Chỉ định", "Điều trị cao huyết áp."),
                (name, "Tương tác thuốc", "Thuốc trị cao huyết áp khác."),
            )
        ],
    )
    pipeline.llm.generate = lambda prompt: "Hapresa và Hapresb"
    result = pipeline.run("Có những thuốc trị cao huyết áp nào?")

    # Every drug reached the prompt, but only the ones named are cited.
    assert found(result) == [("Hapresa", "Chỉ định"), ("Hapresb", "Chỉ định")]
    assert all(f"Tên thuốc: {name}\n" in result["context"] for name in names)
    assert "Thuốc trị cao huyết áp khác." not in result["context"]
    assert result["answer"].endswith(RAGPipeline.LIST_NOTE)


def test_list_by_ingredient_covers_every_drug(pipeline):
    names = [f"Zolpara{letter}" for letter in "abcdefgh"]
    add_chunks(
        pipeline,
        [
            (name, "Thành phần hoạt chất", ingredient("Paracetamol"))
            for name in names
        ],
    )
    result = pipeline.run("Thuốc nào chứa paracetamol?")

    assert {drug for drug, _ in found(result)} == set(names)
    assert RAGPipeline.LIST_NOTE not in result["answer"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Thuốc dị ứng nào?", True),
        ("Thuốc trị cao huyết áp có những loại nào?", True),
        ("thuoc nao tri tieu duong", True),
        ("Bị ho uống thuốc gì?", False),
        ("Nebilet kỵ thuốc nào?", False),
        ("Thuốc nào có tác dụng phụ là ho?", False),
    ],
)
def test_asks_for_list(pipeline, query, expected):
    groups, topics = pipeline._plan(
        query, pipeline.drug_catalog.match(query).groups
    )
    assert pipeline._asks_for_list(query, groups, topics) is expected


# Combination drugs were described by their main ingredient only.

def test_every_ingredient_reaches_the_prompt(pipeline):
    table = f"{ingredient('Enalapril')}\n| Hydrochlorothiazide | 25mg |"
    add_chunks(
        pipeline,
        [
            ("Ebitac 25", "Thành phần hoạt chất", table),
            ("Ebitac 25", "Chỉ định", "Điều trị cao huyết áp."),
        ],
    )
    pipeline.run("Công dụng của Ebitac?")

    assert (
        "Hoạt chất: Enalapril (1mg); Hydrochlorothiazide (25mg)"
        in pipeline.llm.prompts[0]
    )


# Misspelt names were refused without help.

def test_misspelt_name_gets_a_question_not_an_answer(pipeline):
    result = pipeline.run("Nebilett trị bệnh gì?")

    assert 'không tìm thấy "Nebilett"' in result["answer"]
    assert "**Nebilet**" in result["answer"]
    assert result["results"] == []
    assert pipeline.llm.prompts == []


def test_misspelt_second_drug_is_pointed_out(pipeline):
    answer = pipeline.run("Nebilet và Arcoxai uống chung được không?")["answer"]

    assert "**Arcoxia**" in answer
    assert "chưa xét đến tên này" in answer
    assert answer.endswith("Câu trả lời")


# Small talk was refused, after a needless search.

def test_greeting_is_answered_without_search_or_llm(pipeline):
    pipeline.hybrid_retriever.retrieve = None
    result = pipeline.run("Xin chào")

    assert result["answer"].startswith("Chào bạn!")
    assert result["results"] == []


def test_thanks_in_a_crisis_still_shows_where_to_get_help(pipeline):
    history = [{"role": "user", "content": "Tôi muốn chết"}]
    answer = pipeline.run("Cảm ơn bạn", history)["answer"]

    assert answer.startswith(RAGPipeline.CRISIS_TEXT)


def test_list_uses_the_passage_that_fits_best_for_each_drug(pipeline):
    # The first passage found counts, even if it is about the ingredient.
    add_chunks(
        pipeline,
        [
            ("Hapresa", "Chỉ định Nebivolol", "Điều trị cao huyết áp."),
            ("Hapresa", "Chỉ định", "Xem tờ hướng dẫn."),
        ],
    )
    result = pipeline.run("Có những thuốc trị cao huyết áp nào?")

    assert ("Hapresa", "Chỉ định Nebivolol") in found(result)
