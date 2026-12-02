import numpy as np

from core.engine import SaeedLMCore


class FakeKnowledgeBase:
    def __init__(self, results=None):
        self.results = results or []

    def search(self, question, top_k=3, min_score=5.0):
        return self.results


def make_core(kb=None, lessons=None):
    vocab = {
        "[UNK]": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[USER]": 3,
        "[ASSISTANT]": 4,
    }

    return SaeedLMCore(
        knowledge_base=kb or FakeKnowledgeBase(),
        lessons=lessons or [],
        vocab=vocab,
        id_to_token={v: k for k, v in vocab.items()},
        transition=np.zeros((5, 5)),
    )


def test_independent_identity():
    result = make_core().respond("من أنت؟")
    assert result.source == "SaeedLM identity"
    assert "SaeedLM" in result.text


def test_greeting():
    result = make_core().respond("السلام عليكم")
    assert result.source == "greeting"
    assert "وعليكم السلام" in result.text


def test_knowledge_retrieval():
    kb = FakeKnowledgeBase([
        (20, {
            "id": "campaign_performance",
            "title": "تحليل أداء الحملات",
            "content": "تحليل أداء الحملات الإعلانية ومؤشرات النجاح."
        }, ["أداء"])
    ])

    result = make_core(kb=kb).respond("تحليل أداء الحملة")
    assert result.source == "knowledge"
    assert "مؤشرات النجاح" in result.text


def test_lesson_retrieval():
    lessons = [{
        "lesson_id": "L01",
        "status": "approved",
        "title": "تحليل الجمهور",
        "content": "تحليل الجمهور المستهدف وتحديد احتياجات العملاء."
    }]

    result = make_core(lessons=lessons).respond(
        "تحليل الجمهور المستهدف"
    )

    assert result.source == "V4 lesson retrieval"


def test_unknown_question_does_not_use_a8_as_reliable_answer():
    result = make_core().respond("سؤال غير معروف")

    assert result.source == "unknown"
    assert "لا أملك" in result.text


def test_a8_remains_available_for_experimental_generation():
    result = make_core()._generate_a8("سؤال تجريبي")

    assert result.source == "A8"
    assert result.text


def test_core_result_structure():
    result = make_core().respond("من أنت؟")
    assert isinstance(result.text, str)
    assert isinstance(result.source, str)


def test_logic_identity_is_allowed_when_explicitly_requested():
    kb = FakeKnowledgeBase([
        (20, {
            "id": "identity_saeed_logic",
            "title": "هوية Saeed LogiC",
            "content": "Saeed LogiC نظام ذكاء تسويقي متخصص."
        }, ["Saeed LogiC"])
    ])

    result = make_core(kb=kb).respond("من هو Saeed LogiC؟")

    assert result.source == "knowledge"
    assert "نظام ذكاء تسويقي" in result.text


def test_saeedlm_identity_does_not_return_logic_identity():
    kb = FakeKnowledgeBase([
        (30, {
            "id": "identity_saeed_logic",
            "title": "هوية Saeed LogiC",
            "content": "Saeed LogiC نظام ذكاء تسويقي متخصص."
        }, ["سعيد"])
    ])

    result = make_core(kb=kb).respond("من أنت؟")

    assert result.source == "SaeedLM identity"
    assert "SaeedLM" in result.text
    assert "Saeed LogiC نظام" not in result.text


def test_marketing_question_mentioning_logic_is_not_identity_request():
    kb = FakeKnowledgeBase([
        (30, {
            "id": "identity_saeed_logic",
            "title": "هوية Saeed LogiC",
            "content": "Saeed LogiC نظام ذكاء تسويقي متخصص."
        }, ["Saeed LogiC"]),
        (25, {
            "id": "marketing_strategy",
            "title": "الاستراتيجية التسويقية",
            "content": "تحدد الاستراتيجية التسويقية الجمهور والأهداف والقنوات."
        }, ["الاستراتيجية"])
    ])

    result = make_core(kb=kb).respond(
        "كيف أضع استراتيجية تسويقية باستخدام Saeed LogiC؟"
    )

    assert result.source == "knowledge"
    assert "الاستراتيجية التسويقية" in result.text


def test_prepared_lesson_is_not_retrieved():
    lessons = [{
        "lesson_id": "L02",
        "status": "prepared_not_trained",
        "title": "تحليل الجمهور",
        "content": "تحليل الجمهور المستهدف وتحديد احتياجات العملاء.",
    }]
    result = make_core(lessons=lessons).respond("تحليل الجمهور المستهدف")
    assert result.source == "unknown"


def test_trained_lesson_is_retrieved():
    lessons = [{
        "lesson_id": "L03",
        "status": "trained",
        "title": "تحليل الجمهور",
        "content": "تحليل الجمهور المستهدف وتحديد احتياجات العملاء.",
    }]
    result = make_core(lessons=lessons).respond("تحليل الجمهور المستهدف")
    assert result.source == "V4 lesson retrieval"


def test_lesson_without_status_is_not_retrieved():
    lessons = [{
        "lesson_id": "L04",
        "title": "تحليل الجمهور",
        "content": "تحليل الجمهور المستهدف وتحديد احتياجات العملاء.",
    }]
    result = make_core(lessons=lessons).respond("تحليل الجمهور المستهدف")
    assert result.source == "unknown"
