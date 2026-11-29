from knowledge.retriever import KnowledgeBase


def test_campaign_performance_retrieval():
    kb = KnowledgeBase()
    results = kb.search("تحليل أداء الحملات الإعلانية")

    assert results
    assert results[0][1]["id"] == "campaign_performance"


def test_ad_generation_retrieval():
    kb = KnowledgeBase()
    results = kb.search("إنشاء إعلان تسويقي")

    assert results
    assert results[0][1]["id"] == "ad_generation"


def test_audience_analysis_retrieval():
    kb = KnowledgeBase()
    results = kb.search("تحليل الجمهور المستهدف")

    assert results
    assert results[0][1]["id"] == "audience_analysis"


def test_marketing_strategy_retrieval():
    kb = KnowledgeBase()
    results = kb.search("استراتيجية التسويق")

    assert results
    assert results[0][1]["id"] == "marketing_strategy"


def test_marketing_channels_retrieval():
    kb = KnowledgeBase()
    results = kb.search("ما أفضل قنوات التسويق؟")

    assert results
    assert results[0][1]["id"] == "marketing_channels"


def test_empty_query_returns_no_results():
    kb = KnowledgeBase()
    assert kb.search("") == []
