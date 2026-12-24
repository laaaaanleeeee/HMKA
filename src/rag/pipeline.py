import logging
import re
import unicodedata

from src.rag import safety
from src.rag.small_talk import reply_to_small_talk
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
        "caution": (
            "thận trọng",
            "lưu ý",
            "chú ý",
        ),
        # Shows the drug class, e.g. that Voltaren is an NSAID.
        "overview": (
            "thông tin nhanh",
            "thành phần hoạt chất",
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

    COMBINATION_KEYWORDS = (
        "tương tác",
        "uống chung",
        "dùng chung",
        "sử dụng chung",
        "chung với",
        "uống cùng",
        "dùng cùng",
        "sử dụng cùng",
        "cùng với",
        "cùng lúc",
        "đồng thời",
        "uống với",
        "dùng với",
        "uống thêm",
        "dùng thêm",
        "kết hợp",
        "phối hợp",
        "được không",
        "có sao không",
        "an toàn không",
    )

    # A warning about using two drugs together is often found under "Thận
    # trọng" or "Chống chỉ định" instead of "Tương tác thuốc".
    COMBINATION_TOPICS = (
        "interaction",
        "contraindication",
        "caution",
        "overview",
    )

    COMPARISON_KEYWORDS = (
        "so sánh",
        "khác gì",
        "khác nhau",
        "khác biệt",
        "giống nhau",
        "tốt hơn",
        "mạnh hơn",
        "hiệu quả hơn",
        "an toàn hơn",
    )

    COMPARISON_TOPICS = (
        "overview",
        "indication",
        "contraindication",
        "dosage",
        "side_effect",
        "interaction",
    )

    LIST_KEYWORDS = (
        "thuốc nào",
        "các thuốc",
        "những thuốc",
        "loại nào",
        "các loại",
        "những loại",
        "liệt kê",
        "danh sách",
    )

    CONTAIN_KEYWORDS = (
        "chứa",
        "hoạt chất",
        "thành phần",
        "thuốc nào có",
        "loại nào",
        "các loại",
        "những loại",
    )

    # "Thuốc nào gây buồn ngủ?" is not answered by what drugs are used for.
    NOT_ABOUT_USE_KEYWORDS = (
        "gây",
        "làm",
        "của",
        "chứa",
        "an toàn",
        "tránh",
        "kiêng",
        "không được",
        "ảnh hưởng",
    )

    LIST_NOTE = (
        "*Danh sách này lấy từ dữ liệu hiện có và có thể chưa đầy đủ.*"
    )
    LIST_CANDIDATES = 400

    # Keeps the prompt small when a question names many drugs.
    MAX_PASSAGES = 40
    TOPIC_CANDIDATES = 15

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

        reply = reply_to_small_talk(query)
        if reply:
            result = {**self._refusal_result(query, query), "answer": reply}
            if in_crisis:
                result["answer"] = f"{self.CRISIS_TEXT}\n\n{reply}"
            return result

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

        groups, topics = self._plan(search_query, match.groups)
        is_list = self._asks_for_list(search_query, groups, topics)

        if is_list:
            candidates = self._retrieve_one_per_drug(
                search_query, groups, match.unknown_words
            )
        else:
            candidates = self._retrieve(search_query, groups, topics)

        if groups and topics and not is_list:
            # Passages on other topics are never used: do not rank them.
            relevant = {
                id(candidate)
                for topic in topics
                for candidate in self.filter_results_by_intent(
                    candidates, topic
                )
            }
            candidates = [c for c in candidates if id(c) in relevant]

        # Rank everything, so that filtering cannot run out of results.
        ranked_results = self.reranker.rerank(
            query=search_query,
            candidates=candidates,
            top_k=len(candidates),
        )

        if not groups:
            ranked_results = self._keep_relevant(
                ranked_results, match.unknown_words
            )

        if is_list:
            filtered_results = ranked_results[:self.MAX_PASSAGES]
        else:
            filtered_results = self._select_top(
                ranked_results,
                groups=groups,
                intents=topics,
            )

        typo_note = self._typo_note(search_query, match.unknown_words)

        if not filtered_results and typo_note:
            return {
                **self._refusal_result(query, search_query),
                "answer": (
                    f"{typo_note} Hãy kiểm tra tên trên vỏ hộp rồi hỏi lại "
                    "với tên đúng nhé."
                ),
            }

        if not filtered_results:
            logger.info(
                "RAG abstained before LLM: candidates=%d, drug_matched=%s",
                len(candidates),
                bool(groups),
            )
            return self._refusal_result(query, search_query)

        context = self.context_builder.build(
            filtered_results,
            compositions=self.drug_catalog.compositions,
        )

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

        if is_list:
            # Many passages were read; cite only the drugs in the answer.
            filtered_results = [
                result
                for result in filtered_results
                if self.drug_catalog.is_named_in(
                    result["metadata"]["drug_id"], answer
                )
            ] or filtered_results

            if not groups:
                answer = f"{answer}\n\n{self.LIST_NOTE}"

        if typo_note:
            answer = (
                f"{typo_note} Câu trả lời dưới đây chưa xét đến tên này."
                f"\n\n{answer}"
            )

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

    def _plan(
        self,
        query: str,
        groups: list[set[str]],
    ) -> tuple[list[set[str]], list[str]]:
        """Decide which drugs and which topics the answer must cover."""
        topics = self.detect_intents(query)

        if topics == ["overdose"]:
            return groups, topics

        compares = bool(_find_keywords(query, self.COMPARISON_KEYWORDS))

        # "Medrol 16mg khác gì Medrol 4mg?" names two variants of one brand.
        if compares and len(groups) == 1 and 2 <= len(groups[0]) <= 3:
            groups = [{drug_id} for drug_id in sorted(groups[0])]

        if len(groups) < 2:
            return groups, topics

        if compares:
            topics = topics or list(self.COMPARISON_TOPICS)
        elif _find_keywords(query, self.COMBINATION_KEYWORDS):
            topics = list(dict.fromkeys([*topics, *self.COMBINATION_TOPICS]))

        return groups, topics

    def _asks_for_list(
        self,
        query: str,
        groups: list[set[str]],
        topics: list[str],
    ) -> bool:
        """Tell whether the answer is a list of drugs, not one drug."""
        # "Thuốc dị ứng nào?" has words in between.
        asks = _find_keywords(query, self.LIST_KEYWORDS) or re.search(
            r"(?<!\w)(?:thuốc|thuoc) (?:\w+ ){1,4}(?:nào|nao)(?!\w)",
            _normalize_text(query),
        )

        if not asks or set(topics) - {"indication"}:
            return False

        if not groups:
            return True

        # "Thuốc nào chứa ibuprofen?", but not "Nebilet kỵ thuốc nào?".
        return (
            len(groups) == 1
            and len(groups[0]) > 1
            and bool(_find_keywords(query, self.CONTAIN_KEYWORDS))
            and not _find_keywords(query, self.COMBINATION_KEYWORDS)
        )

    def _retrieve_one_per_drug(
        self,
        query: str,
        groups: list[set[str]],
        unknown_words: list[str],
    ) -> list[dict]:
        """Find many drugs instead of many passages about a few drugs."""
        if groups:
            topic = "overview"
            text = f"Thành phần hoạt chất: {query}"
        elif unknown_words or _find_keywords(
            query, self.NOT_ABOUT_USE_KEYWORDS
        ):
            topic = None
            text = query
        else:
            topic = "indication"
            text = f"Chỉ định: {query}"

        results = self.hybrid_retriever.retrieve(
            query=text,
            n_results=self.LIST_CANDIDATES,
            candidate_k=self.LIST_CANDIDATES,
            drug_ids=groups[0] if groups else None,
        )
        best = {}

        for result in self.filter_results_by_intent(
            results, topic, prefer_own=False
        ):
            best.setdefault(result["metadata"]["drug_id"], result)

        return list(best.values())[:self.candidate_k]

    def _typo_note(self, query: str, unknown_words: list[str]) -> str:
        """Ask about names that look misspelt; never correct them silently."""
        notes = []

        for word in unknown_words:
            names = self.drug_catalog.suggest(word)

            if names:
                typed = next(
                    (
                        part
                        for part in re.findall(r"\w+", query)
                        if tokenize(part) == [word]
                    ),
                    word,
                )
                options = " hoặc ".join(f"**{name}**" for name in names)
                notes.append(
                    f'Mình không tìm thấy "{typed}" trong dữ liệu. '
                    f"Có phải bạn muốn hỏi {options}?"
                )

        return " ".join(notes)

    def _retrieve(
        self,
        query: str,
        groups: list[set[str]],
        topics: list[str],
    ) -> list[dict]:
        """Search each drug on its own, so that none crowds out another."""
        count = self.candidate_k

        if len(groups) > 3:
            count = max(1, 3 * count // len(groups))

        searches = [(query, count, group) for group in groups or [None]]

        # Dozens of products contain paracetamol. One search cannot return
        # every topic for all of them, so search topic by topic as well.
        if len(groups) > 1:
            searches += [
                (
                    f"{self.INTENT_SECTIONS[topic][0]}: {query}",
                    self.TOPIC_CANDIDATES,
                    group,
                )
                for group in groups
                if len(group) > 3
                for topic in topics
            ]

        candidates = {}

        for text, limit, group in searches:
            for item in self.hybrid_retriever.retrieve(
                query=text,
                n_results=limit,
                candidate_k=limit,
                drug_ids=group,
            ):
                metadata = item["metadata"]
                key = (
                    metadata["drug_id"],
                    metadata["section"],
                    metadata["chunk_index"],
                )
                candidates.setdefault(key, item)

        return list(candidates.values())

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

        limit = max(self.top_k * max(1, len(intents)), 2 * len(queues))
        limit = min(limit, self.MAX_PASSAGES)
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
        prefer_own: bool = True,
    ) -> list[dict]:
        """Keep the sections that answer the kind of question asked.

        A drug page has its own sections ("Liều lượng - Cách dùng") and
        general ones about the ingredient ("Liều dùng Perindopril"). The
        general ones are used only for drugs without a section of their own,
        unless `prefer_own` is false.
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
                and (
                    not prefer_own
                    or result["metadata"]["drug_id"] not in covered
                )
            )
        ]
