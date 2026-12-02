"""Independent response engine for SaeedLM."""

import re
from dataclasses import dataclass

import numpy as np


TOKEN_PATTERN = re.compile(
    r'\[(?:USER|ASSISTANT|SYSTEM)\]'
    r'|[^\W\d_]+'
    r'|\d+'
    r'|[^\w\s]',
    re.UNICODE,
)

GREETINGS = {
    "السلام عليكم": "وعليكم السلام ورحمة الله وبركاته، أهلاً بك!",
    "سلام عليكم": "وعليكم السلام ورحمة الله وبركاته، أهلاً بك!",
    "مرحبا": "مرحباً بك! كيف أستطيع مساعدتك؟",
    "اهلا": "أهلاً وسهلاً بك!",
    "صباح الخير": "صباح النور والسرور!",
    "مساء الخير": "مساء النور والسرور!",
    "كيف حالك": "أنا SaeedLM، جاهز لمساعدتك!",
    "من انت": "أنا SaeedLM، نموذج لغوي تجريبي قيد التطوير.",
    "من الذي برمجك": "طوّر سعيد المسوري مشروع SaeedLM.",
    "من برمجك": "طوّر سعيد المسوري مشروع SaeedLM.",
    "تعرف سعيد المسوري": "سعيد المسوري هو صاحب مشروع SaeedLM ومطوّره.",
}

IDENTITY_QUERIES = {
    "من انت",
    "عرف بنفسك",
    "من انت يا سعيد ال ام",
}

IGNORED_LESSON_WORDS = {
    "من", "ما", "هو", "هي", "في", "على", "عن", "هل"
}


def normalize(text):
    text = str(text or "").strip().lower()
    text = text.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه",
    }))
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = re.sub(r"[؟،؛,.!?;:]+", " ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class CoreResult:
    text: str
    source: str


class SaeedLMCore:
    """Coordinates responses; A8 is experimental, not a trusted fallback."""

    def __init__(
        self,
        knowledge_base,
        lessons,
        vocab,
        id_to_token,
        transition,
        rng=None,
    ):
        self.knowledge_base = knowledge_base
        self.lessons = lessons or []
        self.vocab = vocab
        self.id_to_token = id_to_token
        self.transition = np.asarray(transition)
        self.rng = rng or np.random.default_rng()

    @staticmethod
    def search_lessons(question, lessons, limit=2):
        query = set(normalize(question).split())
        query -= IGNORED_LESSON_WORDS

        if not query:
            return []

        results = []

        for lesson in lessons:
            if lesson.get("status") not in {"approved", "trained"}:
                continue

            fields = " ".join(
                str(lesson.get(key, ""))
                for key in (
                    "title", "objective", "content",
                    "exercise", "assessment"
                )
            )
            words = set(normalize(fields).split())
            score = len(query & words)

            if score >= 2:
                results.append((score, lesson))

        results.sort(key=lambda item: item[0], reverse=True)
        return results[:limit]

    def _generate_a8(self, question):
        tokens = TOKEN_PATTERN.findall(question)

        if not tokens:
            return CoreResult(
                "اكتب سؤالاً أو عبارة أولاً.",
                "input",
            )

        ids = [
            self.vocab.get(token, self.vocab["[UNK]"])
            for token in tokens
        ]
        current = ids[-1]
        generated = []

        blocked = [
            self.vocab[token]
            for token in ("[BOS]", "[USER]", "[UNK]", "[SYSTEM]")
            if token in self.vocab
        ]
        eos = self.vocab["[EOS]"]

        for _ in range(35):
            probs = self.transition[current].copy()
            probs[blocked] = 0.0
            total = probs.sum()

            if not np.isfinite(total) or total <= 0:
                break

            current = int(
                self.rng.choice(
                    len(probs),
                    p=probs / total,
                )
            )

            if current == eos:
                break

            token = self.id_to_token.get(current, "")
            if token and not token.startswith("["):
                generated.append(token)

        answer = " ".join(generated).strip()

        return CoreResult(
            answer or "لم يتمكن النموذج من توليد إجابة. جرّب عبارة أخرى.",
            "A8",
        )

    def respond(self, question):
        normalized = normalize(question)

        # 1. هوية SaeedLM المستقلة
        if normalized in IDENTITY_QUERIES:
            return CoreResult(
                "أنا SaeedLM، مساعد لغوي عربي متخصص في التسويق الرقمي، "
                "ومشروع لغوي مستقل عن Saeed LogiC.",
                "SaeedLM identity",
            )

        # 2. التحيات
        for greeting, reply in sorted(
            GREETINGS.items(),
            key=lambda item: len(normalize(item[0])),
            reverse=True,
        ):
            phrase = normalize(greeting)
            if normalized == phrase or normalized.startswith(phrase + " "):
                return CoreResult(reply, "greeting")

        # 3. قاعدة المعرفة
        try:
            matches = self.knowledge_base.search(
                question,
                top_k=3,
                min_score=5.0,
            )

            for score, entry, matched in matches:
                content = str(entry.get("content", "")).strip()
                combined = (
                    str(entry.get("title", "")) + " " + content
                ).lower()

                logic_identity_phrases = (
                    "من هو saeed logic",
                    "من هي saeed logic",
                    "ما هو saeed logic",
                    "ماهي saeed logic",
                    "ما هي saeed logic",
                    "عرف saeed logic",
                    "عرفني على saeed logic",
                    "حدثني عن saeed logic",
                    "من هو سعيد لوجيك",
                    "ما هو سعيد لوجيك",
                )

                asks_logic_identity = any(
                    phrase in normalized
                    for phrase in logic_identity_phrases
                )

                is_logic_identity = (
                    "saeed logic" in combined or "سعيد لوجيك" in combined
                )

                if is_logic_identity and not asks_logic_identity:
                    continue

                if content:
                    return CoreResult(content, "knowledge")

        except Exception:
            pass

        # 4. استرجاع الدروس
        try:
            lesson_matches = self.search_lessons(
                question,
                self.lessons,
            )

            if lesson_matches:
                content = str(
                    lesson_matches[0][1].get("content", "")
                ).strip()

                if content:
                    return CoreResult(content, "V4 lesson retrieval")

        except Exception:
            pass

        # 5. لا تستخدم A8 كإجابة تلقائية غير موثوقة
        return CoreResult(
            "لا أملك حاليًا معلومات موثوقة كافية للإجابة عن هذا السؤال. "
            "يمكنني المساعدة إذا زودتني بمصدر أو تفاصيل إضافية.",
            "unknown",
        )
