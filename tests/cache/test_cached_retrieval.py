def test_cache_miss_calls_source(service, cache, retrieval):
    result = service.retrieve("What is my hospitalization coverage?")
    assert retrieval.call_count == 1
    assert result[0].content == "Hospitalization coverage is 5 lakh."
    assert retrieval.last_principals == ("customer_1",)
    assert len(cache.data) == 1


def test_cache_hit_skips_source(service, cache, retrieval):
    question = "What is my hospitalization coverage?"
    first_result = service.retrieve(question)
    second_result = service.retrieve(question)
    assert retrieval.call_count == 1
    assert first_result == second_result
    assert len(cache.data) == 1
