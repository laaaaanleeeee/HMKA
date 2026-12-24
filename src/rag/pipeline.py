import logging
import re
import unicodedata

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


class RAGPipeline:
    REFUSAL_TEXT = (
        "Không tìm thấy thông tin này trong tài liệu được cung cấp."
    )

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

    # The first match wins, so "quá liều" must come before "liều".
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
        search_query = query

        if self.query_rewriter is not None and history:
            search_query = self.query_rewriter.rewrite(
                query=query,
                history=history,
            )

        logger.info(
            "RAG started: history=%s, query_length=%d",
            bool(history),
            len(search_query),
        )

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
            self.filter_results_by_intent(
                query=search_query,
                results=ranked_results,
            ),
            match.groups,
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
    ) -> list[dict]:
        """Take the best results, in turn for each drug that was named."""
        if len(groups) < 2:
            return results[:self.top_k]

        queues = [
            [r for r in results if r["metadata"]["drug_id"] in group]
            for group in groups
        ]
        selected = []

        for rank in range(self.top_k):
            for queue in queues:
                if rank < len(queue) and queue[rank] not in selected:
                    selected.append(queue[rank])

        return selected[:max(self.top_k, len(groups))]

    @classmethod
    def detect_intent(cls, query: str) -> str | None:
        query = _normalize_text(query)

        # Accents are dropped from the keywords only for questions typed
        # without them: "liệu" and "liều" are different words.
        typed_without_accents = query == strip_accents(query)
        if typed_without_accents:
            query = query.replace("tai lieu", "")

        for intent, keywords in cls.QUERY_INTENTS:
            for keyword in keywords:
                if typed_without_accents:
                    keyword = strip_accents(keyword)
                if keyword in query:
                    return intent

        return None

    def filter_results_by_intent(
        self,
        query: str,
        results: list[dict],
    ) -> list[dict]:
        """Keep the sections that answer the kind of question asked.

        A drug page has its own sections ("Liều lượng - Cách dùng") and
        general ones about the ingredient ("Liều dùng Perindopril"). The
        general ones are used only for drugs without a section of their own.
        """
        intent = self.detect_intent(query)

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
