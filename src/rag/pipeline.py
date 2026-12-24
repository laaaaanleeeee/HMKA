import logging
import re
import unicodedata

from src.rag import safety
from src.retrieval.drug_catalog import DrugCatalog, strip_accents, tokenize

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _canonical_section(text: str) -> str:
    text = _normalize_text(text)
    text = re.sub(r"[-–—&:]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _find_keywords(query: str, keywords: tuple[str, ...]) -> list[str]:
    """Return the keywords in the question, in the form they were typed."""
    query = _normalize_text(query)

    # Accents are dropped from the keywords only for questions typed
    # without them: "liệu" and "liều" are different words.
    if query == strip_accents(query):
        query = query.replace("tai lieu", " ")
        keywords = tuple(strip_accents(keyword) for keyword in keywords)

    return [
        keyword
        for keyword in keywords
        if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", query)
    ]


class RAGPipeline:
    REFUSAL_TEXT = (
        "Không tìm thấy thông tin này trong tài liệu được cung cấp."
    )

    # Added by code, not by the LLM, so that they can never be left out.
    EMERGENCY_TEXT = safety.EMERGENCY_TEXT
    CRISIS_TEXT = safety.CRISIS_TEXT

    INTENT_SECTIONS = {
        "overdose": (
            "quá liều",
        ),
        "indication": (
            "công dụng",
            "chỉ định",
        ),
        "contraindication": (
            "chống chỉ định",
        ),
        "dosage": (
            "liều lượng cách dùng",
            "liều dùng",
            "liều lượng",
            "cách dùng",
            "liều",
        ),
        "side_effect": (
            "tác dụng phụ",
            "tác dụng ngoài ý muốn",
        ),
        "interaction": (
            "tương tác thuốc",
            "tương tác",
        ),
    }

    # Longer phrases come first: "quá liều" before "liều" and
    # "chống chỉ định" before "chỉ định".
    QUERY_INTENTS = (
        (
            "overdose",
            (
                "quá liều",
                "ngộ độc",
            ),
        ),
        (
            "contraindication",
            (
                "chống chỉ định",
                "không được dùng",
                "không nên dùng",
            ),
        ),
        (
            "side_effect",
            (
                "tác dụng phụ",
                "tác dụng ngoài ý muốn",
                "tác dụng không mong muốn",
            ),
        ),
        (
            "interaction",
            (
                "tương tác thuốc",
                "tương tác",
                "phối hợp với",
                "dùng cùng",
            ),
        ),
        (
            "dosage",
            (
                "liều dùng",
                "liều lượng",
                "cách dùng",
                "liều",
            ),
        ),
        (
            "indication",
            (
                "công dụng",
                "chỉ định",
                "điều trị bệnh gì",
                "dùng để làm gì",
                "thuốc này trị gì",
                "thuốc này chữa gì",
                "có tác dụng gì",
            ),
        ),
    )

    def __init__(
        self,
        hybrid_retriever,
        reranker,
        context_builder,
        prompt_builder,
        llm,
        query_rewriter=None,
        safety_checker=None,
        candidate_k: int = 50,
        top_k: int = 5,
        min_score: float = -4.0,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.llm = llm
        self.query_rewriter = query_rewriter
        self.safety_checker = safety_checker
        self.candidate_k = candidate_k
        self.top_k = top_k
        # Lowest reranker score accepted when no known drug is named. On the
        # current data, off-topic questions score below -6 and most
        # medication questions above -2.5.
        self.min_score = min_score
        self.drug_catalog = DrugCatalog(
            documents=hybrid_retriever.bm25_retriever.documents,
            metadatas=hybrid_retriever.bm25_retriever.metadatas,
        )

    def _refusal_result(
        self,
        query: str,
        search_query: str,
    ) -> dict:
        return {
            "query": query,
            "rewritten_query": search_query,
            "answer": self.REFUSAL_TEXT,
            "results": [],
            "context": "",
        }

    def run(
        self,
        query: str,
        history: list[dict] | None = None,
    ) -> dict:
        history = history or []

        if safety.is_self_harm(query):
            return self._crisis_result(query, query)

        # The answer shows a crisis that only the LLM check noticed.
        in_crisis = any(
            safety.CRISIS_ANSWER in message["content"]
            or (
                message["role"] == "user"
                and safety.is_self_harm(message["content"])
            )
            for message in history
        )
        history = [
            {**message, "content": self._without_warnings(message["content"])}
            for message in history
        ]
        search_query = self._rewrite(query, history)

        # "Thế amitriptylin thì sao?" may only now show what is asked.
        if safety.is_self_harm(search_query) or (
            in_crisis
            and (
                safety.asks_amount(query)
                or safety.asks_amount(search_query)
            )
        ):
            return self._crisis_result(query, search_query)

        emergency = safety.is_emergency(query) or safety.is_emergency(
            search_query
        )

        if not emergency:
            level = self._check_safety(query, search_query)

            if level == safety.SafetyChecker.CRISIS:
                return self._crisis_result(query, search_query)

            emergency = level == safety.SafetyChecker.EMERGENCY

        result = self._answer(query, search_query)
        warning = None

        if in_crisis or safety.mentions_self_harm(query):
            warning = self.CRISIS_TEXT
        elif emergency:
            warning = self.EMERGENCY_TEXT

        if warning:
            result["answer"] = f"{warning}\n\n{result['answer']}"

        return result

    def _check_safety(self, query: str, search_query: str) -> str | None:
        """Ask the LLM, except for plain look-ups of a known drug."""
        if self.safety_checker is None or (
            safety.is_plain_lookup(query)
            and self.drug_catalog.match(search_query).groups
        ):
            return None

        question = query
        if search_query != query:
            question = f"{query}\n(Nghĩa đầy đủ: {search_query})"

        return self.safety_checker.check(question)

    def _crisis_result(self, query: str, search_query: str) -> dict:
        """Offer help without searching or calling the LLM."""
        logger.info("RAG skipped: possible self-harm")
        return {
            **self._refusal_result(query, search_query),
            "answer": f"{self.CRISIS_TEXT}\n\n{safety.CRISIS_ANSWER}",
        }

    def _without_warnings(self, text: str) -> str:
        # Otherwise "quá liều" in an earlier warning could leak into the
        # rewritten question.
        for warning in (
            self.EMERGENCY_TEXT,
            self.CRISIS_TEXT,
            safety.CRISIS_ANSWER,
        ):
            text = text.replace(warning, "")
        return text.strip()

    def _rewrite(self, query: str, history: list[dict]) -> str:
        if self.query_rewriter is None or not history:
            return query

        return self.query_rewriter.rewrite(query=query, history=history)

    def _answer(self, query: str, search_query: str) -> dict:
        logger.info("RAG started: query_length=%d", len(search_query))

        match = self.drug_catalog.match(search_query)

        candidates = self.hybrid_retriever.retrieve(
            query=search_query,
            n_results=self.candidate_k,
            candidate_k=self.candidate_k,
            drug_ids=match.drug_ids or None,
        )

        # Rank everything, so that filtering cannot run out of results.
        ranked_results = self.reranker.rerank(
            query=search_query,
            candidates=candidates,
            top_k=len(candidates),
        )

        if not match.groups:
            ranked_results = self._keep_relevant(
                ranked_results, match.unknown_words
            )

        filtered_results = self._select_top(
            ranked_results,
            groups=match.groups,
            intents=self.detect_intents(search_query),
        )

        if not filtered_results:
            logger.info(
                "RAG abstained before LLM: candidates=%d, drug_matched=%s",
                len(candidates),
                bool(match.groups),
            )
            return self._refusal_result(query, search_query)

        context = self.context_builder.build(filtered_results)

        if not context or not context.strip():
            return self._refusal_result(query, search_query)

        prompt = self.prompt_builder.build(
            context=context,
            question=search_query,
        )
        answer = self.llm.generate(prompt)

        # The passages did not answer the question, so do not cite them.
        if answer.strip() == self.REFUSAL_TEXT:
            return self._refusal_result(query, search_query)

        logger.info(
            "RAG completed: candidates=%d, final_results=%d",
            len(candidates),
            len(filtered_results),
        )

        return {
            "query": query,
            "rewritten_query": search_query,
            "answer": answer,
            "results": filtered_results,
            "context": context,
        }

    def _keep_relevant(
        self,
        results: list[dict],
        unknown_words: list[str],
    ) -> list[dict]:
        """Guard questions that name no known drug.

        Off-topic questions score low. An unknown name, such as a drug that
        is not in the data, must appear in the text itself; otherwise the
        answer would be about a different drug.
        """
        return [
            result
            for result in results
            if result["reranker_score"] >= self.min_score
            and set(unknown_words) <= set(tokenize(result["text"]))
        ]

    def _select_top(
        self,
        results: list[dict],
        groups: list[set[str]],
        intents: list[str],
    ) -> list[dict]:
        """Take the best results in turn for each drug and each topic."""
        queues = []

        for intent in intents or [None]:
            matching = self.filter_results_by_intent(results, intent)
            queues += [
                [r for r in matching if r["metadata"]["drug_id"] in group]
                for group in groups
            ] or [matching]

        limit = max(self.top_k * max(1, len(intents)), len(queues))
        selected = []

        for rank in range(limit):
            for queue in queues:
                if rank < len(queue) and queue[rank] not in selected:
                    selected.append(queue[rank])

        return selected[:limit]

    @classmethod
    def detect_intents(cls, query: str) -> list[str]:
        """Return every topic asked about, e.g. uses and side effects."""
        query = _normalize_text(query)
        intents = []

        for intent, keywords in cls.QUERY_INTENTS:
            found = _find_keywords(query, keywords)

            if not found:
                continue

            # Normal dosage must never answer an overdose question.
            if intent == "overdose":
                return [intent]

            intents.append(intent)

            for keyword in found:
                query = query.replace(keyword, "|")

        return intents

    def filter_results_by_intent(
        self,
        results: list[dict],
        intent: str | None,
    ) -> list[dict]:
        """Keep the sections that answer the kind of question asked.

        A drug page has its own sections ("Liều lượng - Cách dùng") and
        general ones about the ingredient ("Liều dùng Perindopril"). The
        general ones are used only for drugs without a section of their own.
        """
        if intent is None:
            return results

        allowed_sections = {
            _canonical_section(section)
            for section in self.INTENT_SECTIONS[intent]
        }
        own_results = []
        general_results = []

        for result in results:
            metadata = result["metadata"]
            section = _canonical_section(metadata["section"])
            drug_name = _canonical_section(metadata["drug_name"])

            if section in allowed_sections or section in {
                f"{allowed} {drug_name}" for allowed in allowed_sections
            }:
                own_results.append(result)
            elif any(
                section.startswith(f"{allowed} ")
                for allowed in allowed_sections
            ) or (
                # Overdose advice is often a paragraph in another section.
                intent == "overdose"
                and "quá liều" in _normalize_text(result["text"])
            ):
                general_results.append(result)

        covered = {result["metadata"]["drug_id"] for result in own_results}

        return [
            result
            for result in results
            if result in own_results
            or (
                result in general_results
                and result["metadata"]["drug_id"] not in covered
            )
        ]
