from __future__ import annotations

from dataclasses import dataclass
import re

from .config import RetrievalConfig


@dataclass(frozen=True)
class AttributeTerm:
    category: str
    text: str
    weight: float = 1.0
    is_phrase: bool = False


@dataclass(frozen=True)
class QueryUnderstandingResult:
    normalized_query: str
    enriched_query: str
    terms: tuple[AttributeTerm, ...]


class QueryUnderstanding:
    _SCENE_INDOOR_TERMS = {"office", "studio", "mall", "store", "restaurant", "cafe", "home"}
    _SCENE_OUTDOOR_TERMS = {"park", "street", "garden", "beach", "sidewalk"}
    _PHRASE_RULES = (
        ("color", "garment", "garment"),
        ("style", "garment", "garment"),
        ("scene", "object", "object"),
    )

    _CATEGORY_TERMS: dict[str, dict[str, str]] = {
        "color": {
            "black": "black",
            "white": "white",
            "blue": "blue",
            "navy": "navy",
            "sky blue": "sky blue",
            "light blue": "light blue",
            "red": "red",
            "green": "green",
            "olive": "olive",
            "yellow": "yellow",
            "gold": "gold",
            "orange": "orange",
            "pink": "pink",
            "purple": "purple",
            "violet": "violet",
            "brown": "brown",
            "beige": "beige",
            "tan": "tan",
            "gray": "gray",
            "grey": "gray",
            "silver": "silver",
            "cream": "cream",
            "maroon": "maroon",
            "burgundy": "burgundy",
            "teal": "teal",
            "turquoise": "turquoise",
            "khaki": "khaki",
            "denim": "denim",
        },
        "garment": {
            "blazer jacket": "blazer jacket",
            "polo shirt": "polo shirt",
            "raincoat": "raincoat",
            "suit jacket": "suit jacket",
            "trench coat": "trench coat",
            "windbreaker": "windbreaker",
            "overcoat": "overcoat",
            "tie": "tie",
            "t shirt": "t-shirt",
            "tee shirt": "t-shirt",
            "shirt": "shirt",
            "blouse": "blouse",
            "top": "top",
            "dress": "dress",
            "gown": "gown",
            "skirt": "skirt",
            "jeans": "jeans",
            "trousers": "trousers",
            "pants": "pants",
            "blazer": "blazer",
            "jacket": "jacket",
            "coat": "coat",
            "sweater": "sweater",
            "cardigan": "cardigan",
            "hoodie": "hoodie",
            "sweatshirt": "sweatshirt",
            "suit": "suit",
            "vest": "vest",
            "shorts": "shorts",
            "leggings": "leggings",
            "jumpsuit": "jumpsuit",
            "romper": "romper",
            "attire": "attire",
            "outfit": "outfit",
            "clothing": "clothing",
            "apparel": "apparel",
        },
        "style": {
            "professional": "professional",
            "business": "business",
            "formal": "formal",
            "casual": "casual",
            "sporty": "sporty",
            "athleisure": "athleisure",
            "streetwear": "streetwear",
            "elegant": "elegant",
            "modern": "modern",
            "vintage": "vintage",
            "minimalist": "minimalist",
            "bohemian": "bohemian",
            "luxury": "luxury",
            "chic": "chic",
            "trendy": "trendy",
            "classic": "classic",
            "smart casual": "smart casual",
            "tailored": "tailored",
        },
        "scene": {
            "modern office": "modern office",
            "office": "office",
            "park": "park",
            "street": "street",
            "sidewalk": "sidewalk",
            "studio": "studio",
            "runway": "runway",
            "beach": "beach",
            "home": "home",
            "garden": "garden",
            "cafe": "cafe",
            "restaurant": "restaurant",
            "mall": "mall",
            "store": "store",
            "outdoor": "outdoor",
            "indoor": "indoor",
        },
        "object": {
            "bag": "bag",
            "backpack": "backpack",
            "handbag": "handbag",
            "purse": "purse",
            "bench": "bench",
            "shoes": "shoes",
            "sneakers": "sneakers",
            "heels": "heels",
            "boots": "boots",
            "hat": "hat",
            "cap": "cap",
            "sunglasses": "sunglasses",
            "belt": "belt",
            "scarf": "scarf",
            "watch": "watch",
            "umbrella": "umbrella",
            "bicycle": "bicycle",
            "car": "car",
            "chair": "chair",
            "table": "table",
            "mirror": "mirror",
        },
        "action": {
            "sitting": "sitting",
            "standing": "standing",
            "walking": "walking",
            "running": "running",
            "holding": "holding",
            "wearing": "wearing",
            "posing": "posing",
            "looking": "looking",
            "reading": "reading",
            "talking": "talking",
            "leaning": "leaning",
            "dancing": "dancing",
            "smiling": "smiling",
            "riding": "riding",
            "carrying": "carrying",
        },
    }

    def __init__(self, config: RetrievalConfig | None = None) -> None:
        self._phrase_weight = config.phrase_attribute_weight if config is not None else 1.15

    def parse(self, query: str) -> QueryUnderstandingResult:
        normalized_query = self._normalize(query)
        matches = self._extract_terms(normalized_query)
        enriched_query = self._enrich(normalized_query, matches)
        return QueryUnderstandingResult(
            normalized_query=normalized_query,
            enriched_query=enriched_query,
            terms=tuple(matches),
        )

    def extract_attributes(self, query: str) -> list[AttributeTerm]:
        return self._extract_terms(self._normalize(query))

    def _normalize(self, query: str) -> str:
        normalized = re.sub(r"\s+", " ", query.strip().lower())
        if not normalized:
            raise ValueError("query must not be empty")
        return normalized

    def _extract_terms(self, query: str) -> list[AttributeTerm]:
        individual_terms = self._extract_individual_terms(query)
        phrase_terms = self._bind_phrase_terms(query)
        return individual_terms + phrase_terms

    def _extract_individual_terms(self, query: str) -> list[AttributeTerm]:
        candidates: list[tuple[str, str, str]] = []
        for category, term_map in self._CATEGORY_TERMS.items():
            for raw_term, canonical in term_map.items():
                candidates.append((category, raw_term, canonical))

        candidates.sort(key=lambda item: (-len(item[1]), item[1], item[0]))

        occupied_spans: list[tuple[int, int]] = []
        matches: list[tuple[int, AttributeTerm]] = []
        for category, raw_term, canonical in candidates:
            pattern = self._term_pattern(raw_term)
            for match in pattern.finditer(query):
                span = match.span()
                if self._overlaps(span, occupied_spans):
                    continue
                occupied_spans.append(span)
                matches.append((span[0], AttributeTerm(category=category, text=canonical)))
        matches.sort(key=lambda item: (item[0], item[1].category, item[1].text))
        return [term for _, term in matches]

    def _bind_phrase_terms(self, query: str) -> list[AttributeTerm]:
        candidates: list[tuple[str, str]] = []
        for left_category, right_category, phrase_category in self._PHRASE_RULES:
            left_terms = self._CATEGORY_TERMS[left_category].values()
            right_terms = self._CATEGORY_TERMS[right_category].values()
            for left_term in left_terms:
                for right_term in right_terms:
                    candidates.append((phrase_category, f"{left_term} {right_term}"))

        candidates.sort(key=lambda item: (-len(item[1]), item[1], item[0]))

        occupied_spans: list[tuple[int, int]] = []
        matches: list[tuple[int, AttributeTerm]] = []
        seen: set[tuple[str, str]] = set()
        for category, phrase_text in candidates:
            pattern = self._term_pattern(phrase_text)
            for match in pattern.finditer(query):
                span = match.span()
                key = (category, phrase_text)
                if key in seen or self._overlaps(span, occupied_spans):
                    continue
                seen.add(key)
                occupied_spans.append(span)
                matches.append(
                    (
                        span[0],
                        AttributeTerm(
                            category=category,
                            text=phrase_text,
                            weight=self._phrase_weight,
                            is_phrase=True,
                        ),
                    )
                )

        matches.sort(key=lambda item: (item[0], item[1].category, item[1].text))
        return [term for _, term in matches]

    def _term_pattern(self, term: str) -> re.Pattern[str]:
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        return re.compile(rf"(?<!\w){escaped}(?!\w)")

    def _overlaps(self, span: tuple[int, int], occupied_spans: list[tuple[int, int]]) -> bool:
        start, end = span
        for occupied_start, occupied_end in occupied_spans:
            if start < occupied_end and end > occupied_start:
                return True
        return False

    def _enrich(self, query: str, terms: list[AttributeTerm]) -> str:
        grouped: dict[str, list[str]] = {category: [] for category in self._CATEGORY_TERMS}
        for term in terms:
            grouped[term.category].append(term.text)

        clauses: list[str] = []

        garment_clause = self._join_unique(grouped["garment"])
        style_clause = self._join_unique(grouped["style"])
        color_clause = self._join_unique(grouped["color"])
        if garment_clause:
            apparel_phrase = garment_clause
            if style_clause:
                apparel_phrase = f"{style_clause} {apparel_phrase}"
            if color_clause:
                apparel_phrase = f"{color_clause} {apparel_phrase}"
            clauses.append(f"a person wearing {apparel_phrase}")
        elif style_clause or color_clause:
            descriptor_parts = [part for part in (color_clause, style_clause) if part]
            clauses.append(f"a person in {self._join_parts(descriptor_parts)} clothing")

        scene_clause = self._format_scene_clause(grouped["scene"])
        if scene_clause:
            clauses.append(scene_clause)

        object_clause = self._join_unique(grouped["object"])
        if object_clause:
            clauses.append(f"with {object_clause}")

        action_terms = [term for term in grouped["action"] if term != "wearing"]
        action_clause = self._join_unique(action_terms)
        if action_clause:
            clauses.append(f"while {action_clause}")

        if clauses:
            return self._compose_sentence(clauses)
        return query

    def _join_unique(self, terms: list[str]) -> str:
        unique_terms: list[str] = []
        seen: set[str] = set()
        for term in terms:
            if term not in seen:
                seen.add(term)
                unique_terms.append(term)
        return self._join_parts(unique_terms)

    def _join_parts(self, parts: list[str]) -> str:
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return ", ".join(parts[:-1]) + f" and {parts[-1]}"

    def _compose_sentence(self, clauses: list[str]) -> str:
        first = clauses[0]
        if first.startswith("a person"):
            sentence = first.capitalize()
        else:
            sentence = f"An image of {first}"
        for clause in clauses[1:]:
            sentence += f" {clause}"
        return sentence + "."

    def _format_scene_clause(self, terms: list[str]) -> str:
        scene = self._join_unique(terms)
        if not scene:
            return ""
        if scene in {"office", "modern office"}:
            return "inside a modern office"
        if scene in self._SCENE_INDOOR_TERMS:
            return f"inside a {scene}"
        if scene in self._SCENE_OUTDOOR_TERMS:
            if scene == "street" or scene == "sidewalk":
                return f"on a {scene}"
            return f"in a {scene}"
        return f"in a {scene}"
