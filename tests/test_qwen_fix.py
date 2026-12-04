from common.qwen_fix import (
    is_qwen3,
    strip_thinking,
    thinking_kwargs,
    thinking_token_budget,
)


def test_is_qwen3_matches_only_qwen3():
    assert is_qwen3("Qwen/Qwen3-8B")
    assert not is_qwen3("Qwen/Qwen2.5-7B-Instruct")
    assert not is_qwen3("meta-llama/Llama-3.1-8B-Instruct")


def test_thinking_kwargs_only_for_qwen3():
    assert thinking_kwargs("Qwen/Qwen3-8B") == {"enable_thinking": False}
    assert thinking_kwargs("mistralai/Mistral-7B-Instruct-v0.3") == {}


def test_strip_thinking_removes_matched_and_dangling_blocks():
    assert strip_thinking("<think>reasoning here</think>The answer is 42") == "The answer is 42"
    assert strip_thinking("<think>ran out of budget mid thought") == ""
    assert strip_thinking("plain answer, no think block") == "plain answer, no think block"
    assert strip_thinking("a<think>x</think>b<think>y</think>c") == "abc"


def test_thinking_token_budget_matches_base_for_all_models():
    assert thinking_token_budget("meta-llama/Llama-3.1-8B-Instruct", 64) == 64
    assert thinking_token_budget("Qwen/Qwen3-8B", 64) == 64
    assert thinking_token_budget("Qwen/Qwen3-8B", 16, task=None) == 16


def test_qwen3_gets_a_larger_budget_on_the_verbose_prone_tasks():
    for task in ("trec", "passage_count", "passage_retrieval_en"):
        got = thinking_token_budget("Qwen/Qwen3-8B", 32, task=task)
        assert got > 32, f"{task} should get a larger budget for Qwen3, got {got}"


def test_other_models_are_unaffected_on_the_same_tasks():
    for task in ("trec", "passage_count", "passage_retrieval_en"):
        assert thinking_token_budget("mistralai/Mistral-7B-Instruct-v0.3", 32, task=task) == 32
        assert thinking_token_budget("meta-llama/Llama-3.1-8B-Instruct", 32, task=task) == 32


def test_qwen3_is_unaffected_on_tasks_not_implicated_by_the_diagnosis():
    for task in ("hotpotqa", "gov_report", "qasper", "lcc"):
        assert thinking_token_budget("Qwen/Qwen3-8B", 32, task=task) == 32
