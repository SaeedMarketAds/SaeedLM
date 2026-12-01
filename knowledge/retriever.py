"""SaeedLM knowledge retrieval with relevance-aware scoring."""

import json
import re
import sys
from pathlib import Path

KB_PATH = Path(__file__).resolve().parent / "knowledge.json"

STOPWORDS = {
    "كيف", "ما", "ماذا", "هل", "من", "هو", "هي",
    "في", "على", "عن", "الى", "إلى", "مع",
    "هذا", "هذه", "ذلك", "تلك", "ثم", "او",
    "و", "ان", "أن", "ماهي", "يكون",
}

PERFORMANCE_MARKERS = {
    "اداء", "نتائج", "مؤشر", "نجاح", "تحليل",
    "ctr", "cpc", "cpa", "roas", "نقرات",
    "تحويل", "تكلف", "عائد",
}

KPI_MARKERS = {
    "مؤشر", "نجاح", "ctr", "cpc", "cpa",
    "roas", "نقرات", "تحويل", "تكلف", "عائد",
}

CREATION_MARKERS = {
    "اكتب", "اصنع", "انشاء", "انشئ",
    "صمم", "صياغه", "نسخه",
}

CHANNEL_MARKERS = {
    "قنو", "فيسبوك", "انستغرام",
    "تيك", "يوتيوب", "واتساب",
    "google", "ads",
}


def normalize(text):
    text = str(text or "").lower()
    text = text.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و",
        "ة": "ه",
    }))
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[،؛؟]", " ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return " ".join(text.split())


def canonical_token(token):
    """Normalize common Arabic prefixes and endings for matching."""
    token = token.lower()

    if len(token) > 4 and token.startswith("ال"):
        token = token[2:]

    if len(token) > 5 and token.endswith("يه"):
        token = token[:-2]
    elif len(token) > 5 and token.endswith("ات"):
        token = token[:-2]
    elif len(token) > 4 and token.endswith("ه"):
        token = token[:-1]
    elif len(token) > 4 and token.endswith("ا"):
        token = token[:-1]

    # Explicit Arabic morphology aliases
    aliases = {
        "قناه": "قنوات",
        "قنوات": "قنوات",
        "عايد": "عائد",
        "عوايد": "عائد",
        "نتيج": "نتائج",
        "نتايج": "نتائج",
        "انشي": "انشاء",
    }

    token = aliases.get(token, token)

    return token


def tokens_of(text, remove_stopwords=False):
    words = [canonical_token(w) for w in normalize(text).split()]
    words = [w for w in words if w]

    if remove_stopwords:
        words = [w for w in words if w not in STOPWORDS]

    return words


def contains_phrase(query_tokens, phrase_tokens):
    if not phrase_tokens or len(phrase_tokens) > len(query_tokens):
        return False

    size = len(phrase_tokens)
    for index in range(len(query_tokens) - size + 1):
        if query_tokens[index:index + size] == phrase_tokens:
            return True

    return False


class KnowledgeBase:
    def __init__(self, path=KB_PATH):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        self.entries = data["knowledge_base"]["entries"]

    def _score(self, entry, query, tokens):
        query_tokens = tokens_of(query, remove_stopwords=True)
        query_set = set(query_tokens)

        title_tokens = tokens_of(
            entry.get("title", ""), remove_stopwords=True
        )
        content_tokens = set(
            tokens_of(entry.get("content", ""), remove_stopwords=True)
        )

        score = 0.0
        matched = []
        seen_keywords = set()

        # Keywords: deduplicate after normalization.
        for original in entry.get("keywords", []):
            keyword_tokens = tokens_of(
                original, remove_stopwords=True
            )

            if not keyword_tokens:
                continue

            key = " ".join(keyword_tokens)

            if key in seen_keywords:
                continue

            seen_keywords.add(key)

            if contains_phrase(query_tokens, keyword_tokens):
                weight = 5.0 if len(keyword_tokens) == 1 else 8.0
                score += weight
                matched.append(normalize(original))

        # Strong title relevance.
        title_set = set(title_tokens)
        title_overlap = title_set.intersection(query_set)

        score += min(len(title_overlap), 4) * 3.0

        if (
            len(title_tokens) > 1
            and title_set
            and title_set.issubset(query_set)
        ):
            score += 8.0

        # Limited content overlap; content must not dominate keywords.
        content_overlap = content_tokens.intersection(query_set)
        score += min(len(content_overlap), 5) * 0.4

        # Distinguish campaign analysis from ad creation.
        performance_signals = query_set.intersection(
            PERFORMANCE_MARKERS
        )
        kpi_signals = query_set.intersection(KPI_MARKERS)
        creation_signals = query_set.intersection(CREATION_MARKERS)

        entry_id = entry.get("id", "")

        if entry_id == "campaign_performance":
            if kpi_signals:
                score += 24.0
            elif "اداء" in query_set and performance_signals:
                score += 18.0

        if entry_id == "ad_generation":
            if creation_signals:
                score += 18.0
            if kpi_signals:
                score -= 18.0

        # Give channel-specific questions to the channels entry.
        if entry_id == "marketing_channels":
            if query_set.intersection(CHANNEL_MARKERS):
                score += 10.0

        if (
            entry_id == "marketing_strategy"
            and query_set.intersection(CHANNEL_MARKERS)
            and not creation_signals
        ):
            score -= 5.0

        if score > 0:
            score += float(entry.get("priority", 0)) / 1000.0

        return max(score, 0.0), matched

    def search(self, query, top_k=3, min_score=5.0):
        normalized_query = normalize(query)

        if not normalized_query:
            return []

        tokens = set(tokens_of(query, remove_stopwords=True))
        results = []

        for entry in self.entries:
            score, matched = self._score(
                entry, normalized_query, tokens
            )

            if score >= min_score:
                results.append((score, entry, matched))

        results.sort(key=lambda item: item[0], reverse=True)
        return results[:top_k]


if __name__ == "__main__":
    kb = KnowledgeBase()
    print("Knowledge entries:", len(kb.entries))

    query = " ".join(sys.argv[1:])
    if not query:
        sys.exit(0)

    results = kb.search(query, top_k=3, min_score=5.0)

    if not results:
        print("No sufficiently strong knowledge match.")
        sys.exit(0)

    for index, (score, entry, matched) in enumerate(results, 1):
        print(f"\n[{index}] {entry.get('title', '')}")
        print("ID:", entry.get("id", ""))
        print(f"Score: {score:.2f}")
        print("Matched keywords:", matched)
        print("Content:", entry.get("content", "")[:250])
