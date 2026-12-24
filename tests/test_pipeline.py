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
