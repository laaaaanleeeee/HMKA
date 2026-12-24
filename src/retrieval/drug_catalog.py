"""Recognise which drugs a question is about.

The catalog is built from the indexed chunks, so every drug in the data is
covered. Matching ignores accents and case. It is exact on purpose: mapping
a misspelt name to a similar one could return information on another drug.
"""

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

INGREDIENT_SECTION = "Thành phần hoạt chất"
SUMMARY_SECTION = "Thông tin nhanh"

# The source website shows this HIV drug as the ingredient of a few unrelated
# products, such as Piascledine. Trust it only if the summary agrees.
DEFAULT_INGREDIENT = ("abacavir",)

# A word found in the pages of this many drugs is ordinary vocabulary
# ("siro", "kali"), not a brand name.
COMMON_WORD_MIN_DRUGS = 15

# Words that many unrelated products share. Alone they identify nothing:
# "Panadol Extra" must not match "AB Extra Bone-Care".
GENERIC_NAME_WORDS = {
    "extra", "forte", "fort", "plus", "neo", "siro", "syrup", "gel", "cream",
    "tablet", "tablets", "capsule", "capsules", "clorid", "chlorid",
}

NUMBER_UNIT_PATTERN = re.compile(r"(\d)\s+(mg|mcg|ml|g|iu)\b")
TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)*[a-z]*|[a-z]+")

# One accent-free Vietnamese syllable. Words that do not fit, such as
# "panadol", are foreign words: usually drug names.
VIETNAMESE_SYLLABLE_PATTERN = re.compile(
    r"(?:ngh|ng|nh|gh|gi|kh|ph|th|tr|ch|qu|[bcdghklmnprstvx])?"
    r"(?:uye|uya|uyu|uay|uoi|uou|ieu|yeu|oai|oay|oao|oeo"
    r"|ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|ua|ue|ui|uo|uu|uy|ye"
    r"|[aeiouy])"
    r"(?:ch|ng|nh|[cmnpt])?"
)


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    return text.replace("đ", "d")


def tokenize(text: str) -> list[str]:
    text = NUMBER_UNIT_PATTERN.sub(r"\1\2", strip_accents(text))
    return [_unify_spelling(token) for token in TOKEN_PATTERN.findall(text)]


def _unify_spelling(token: str) -> str:
    # Vietnamese texts write both "amlodipin" and "amlodipine".
    return token[:-1] if len(token) >= 6 and token.endswith("e") else token


def is_foreign_word(token: str) -> bool:
    return (
        len(token) >= 3
        and token.isalpha()
        and not VIETNAMESE_SYLLABLE_PATTERN.fullmatch(token)
    )


def _edit_distance(first: str, second: str) -> int:
    """Count typing mistakes; two swapped letters are one mistake."""
    before, previous = [], list(range(len(second) + 1))
    for row, a in enumerate(first, 1):
        current = [row]
        for column, b in enumerate(second, 1):
            best = min(
                previous[column] + 1,
                current[-1] + 1,
                previous[column - 1] + (a != b),
            )
            if (
                row > 1
                and column > 1
                and a == second[column - 2]
                and first[row - 2] == b
            ):
                best = min(best, before[column - 2] + 1)
            current.append(best)
        before, previous = previous, current
    return previous[-1]


@dataclass
class DrugMatch:
    # One set of drug IDs for each drug or ingredient named in the question.
    groups: list[set[str]] = field(default_factory=list)
    # Foreign words that are neither a known drug nor an ingredient.
    unknown_words: list[str] = field(default_factory=list)

    @property
    def drug_ids(self) -> set[str]:
        return set().union(*self.groups)


class DrugCatalog:
    def __init__(self, documents: list[str], metadatas: list[dict]) -> None:
        self.name_tokens: dict[str, list[str]] = {}
        self.ingredients: dict[tuple, set[str]] = defaultdict(set)
        self.brands: dict[tuple, set[str]] = defaultdict(set)
        # Active ingredients with their amounts, as shown on the drug page.
        self.compositions: dict[str, list[str]] = defaultdict(list)

        drugs_by_word = defaultdict(set)
        summaries = {
            metadata["drug_id"]: text
            for text, metadata in zip(documents, metadatas)
            if metadata["section"] == SUMMARY_SECTION
        }

        for text, metadata in zip(documents, metadatas):
            drug_id = metadata["drug_id"]
            self.name_tokens[drug_id] = tokenize(metadata["drug_name"])

            for token in tokenize(text):
                drugs_by_word[token].add(drug_id)

            if metadata["section"] == INGREDIENT_SECTION:
                self._add_ingredients(
                    drug_id, text, summaries.get(drug_id, "")
                )

        self.common_words = {
            word
            for word, drug_ids in drugs_by_word.items()
            if len(drug_ids) >= COMMON_WORD_MIN_DRUGS
        }

        # A word in the middle of several names is a manufacturer ("Danapha").
        # Variants of one brand ("No-spa", "No-spa forte") count once.
        positions = Counter(
            word
            for _, word in {
                (tokens[0], word)
                for tokens in self.name_tokens.values()
                for word in tokens[1:]
            }
        )
        self.manufacturers = {
            word
            for word, count in positions.items()
            if count >= 2 and (word,) not in self.ingredients
        }

        for drug_id, tokens in self.name_tokens.items():
            for key in self._brand_keys(tokens):
                self.brands[key].add(drug_id)

    def _add_ingredients(
        self, drug_id: str, text: str, summary: str
    ) -> None:
        for name, amount in re.findall(
            r"^\| (.+?) \| (.*?) *\|$", text, re.MULTILINE
        ):
            # The page marks the main ingredient with the word "Chính".
            name = re.sub(r"\s*Chính$", "", name)
            key = tuple(tokenize(name))

            if name == "Tên hoạt chất" or not key:
                continue

            if key == DEFAULT_INGREDIENT and key[0] not in tokenize(summary):
                continue

            has_amount = any(char.isdigit() for char in amount)
            self.compositions[drug_id].append(
                f"{name} ({amount})" if has_amount else name
            )

            if len(key) > 1 or is_foreign_word(key[0]):
                self.ingredients[key].add(drug_id)

    def _is_distinctive(self, word: str) -> bool:
        return is_foreign_word(word) and (
            word not in self.common_words or (word,) in self.ingredients
        )

    def _brand_keys(self, tokens: list[str]) -> list[tuple]:
        """Return the word sequences that identify a brand."""
        brand = []
        for token in tokens:
            if token == "dang":
                break
            if token[0].isdigit():
                # Skip the digit in "G5 Duratrix", stop at a strength.
                if any(len(word) > 1 for word in brand):
                    break
                continue
            brand.append(token)

        for index, word in enumerate(brand):
            if (
                not self._is_distinctive(word)
                or word in GENERIC_NAME_WORDS
                or word in self.manufacturers
            ):
                continue

            keys = [(word,)]
            if index:
                # "No-spa": also accept "no spa" and "nospa".
                keys.append(tuple(brand[:index + 1]))
                keys.append(("".join(brand[:index + 1]),))
            return keys

        # Only ordinary words, e.g. "Kali Clorid": require the full name.
        return [tuple(brand)] if len(brand) > 1 else []

    def match(self, query: str) -> DrugMatch:
        tokens = tokenize(query)
        brand_hits = self._find(tokens, self.brands)
        ingredient_hits = self._find(tokens, self.ingredients)

        # A brand named after its ingredient counts as the ingredient.
        brands = {
            key: drug_ids
            for key, drug_ids in brand_hits.items()
            if key not in self.ingredients
        }
        brand_ids = set().union(*brands.values())

        # "Voltaren và aspirin" is about both, but "Arcoxia (etoricoxib)" is
        # only about Arcoxia, which contains that ingredient.
        others = {
            key: drug_ids
            for key, drug_ids in ingredient_hits.items()
            if not drug_ids & brand_ids
        }
        hits = {**brands, **others} or brand_hits

        known_words = {
            word
            for key in (*brand_hits, *ingredient_hits)
            for word in key
        }

        return DrugMatch(
            groups=self._separate(
                tokens,
                {
                    key: self._narrow(tokens, key, drug_ids)
                    for key, drug_ids in hits.items()
                },
            ),
            unknown_words=[
                token
                for token in dict.fromkeys(tokens)
                if len(token) >= 4
                and is_foreign_word(token)
                and token not in known_words
                and token not in self.common_words
            ],
        )

    def suggest(self, word: str) -> list[str]:
        """Return known names that differ from the word by a typing mistake.

        They are only ever offered as a question: names of different drugs
        can look alike.
        """
        allowed = 1 if len(word) < 8 else 2
        names = {}

        # The longest key gives the best spelling: "No Spa", not "Nospa".
        for key in sorted([*self.brands, *self.ingredients], key=len):
            names["".join(key)] = " ".join(part.capitalize() for part in key)

        distances = {
            shown: _edit_distance(word, name)
            for name, shown in names.items()
            if len(name) >= 4 and abs(len(name) - len(word)) <= allowed
        }
        closest = min(distances.values(), default=allowed + 1)

        if closest > allowed:
            return []

        return sorted(
            name for name, count in distances.items() if count == closest
        )[:3]

    def is_named_in(self, drug_id: str, text: str) -> bool:
        tokens = tokenize(text)
        return any(
            tuple(tokens[start:start + len(key)]) == key
            for key in self._brand_keys(self.name_tokens[drug_id])
            for start in range(len(tokens))
        )

    def _separate(
        self, tokens: list[str], hits: dict[tuple, set[str]]
    ) -> list[set[str]]:
        """Keep one group for each drug that is really named.

        "Solu-Medrol" also contains the name "Medrol", and "No-spa" is found
        both as "spa" and as "no spa".
        """
        def is_part_of(key: tuple, group: set[str]) -> bool:
            return all(
                set(key) <= set(self.name_tokens[drug_id])
                for drug_id in group
            )

        def count(key: tuple) -> int:
            return sum(
                tuple(tokens[start:start + len(key)]) == key
                for start in range(len(tokens))
            )

        groups = []
        for key, group in hits.items():
            if group in groups or any(
                is_part_of(key, other_group)
                and not is_part_of(other_key, group)
                # "Medrol và Solu-Medrol" does name both.
                and count(key) <= count(other_key)
                for other_key, other_group in hits.items()
                if other_group != group
            ):
                continue
            groups.append(group)

        return groups

    @staticmethod
    def _find(tokens: list[str], index: dict) -> dict:
        found = {}
        for size in range(1, max(map(len, index), default=0) + 1):
            for start in range(len(tokens) - size + 1):
                key = tuple(tokens[start:start + size])
                if key in index:
                    found[key] = index[key]
        return found

    def _narrow(
        self, tokens: list[str], key: tuple, drug_ids: set[str]
    ) -> set[str]:
        """Pick the variants named in the question, e.g. "Medsolu 16 mg"."""
        details = {
            token
            for token in tokens
            if token not in key
            and (
                re.fullmatch(r"[\d.,]+[a-z]+", token)
                or self._is_distinctive(token)
            )
        }

        # "Arcoxia 90": a bare number right after the name is a strength.
        end = tokens.index(key[-1]) + 1
        if end < len(tokens) and tokens[end].isdigit():
            details |= {tokens[end], f"{tokens[end]}mg"}

        scores = {
            drug_id: len(details & set(self.name_tokens[drug_id]))
            for drug_id in drug_ids
        }
        best = max(scores.values())
        return {
            drug_id for drug_id, score in scores.items() if score == best
        }
