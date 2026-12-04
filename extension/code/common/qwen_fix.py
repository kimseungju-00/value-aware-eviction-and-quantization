import re

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def is_qwen3(model: str) -> bool:
    return "qwen3" in model.lower()


def thinking_kwargs(model: str) -> dict:
    return {"enable_thinking": False} if is_qwen3(model) else {}


def strip_thinking(text: str) -> str:
    text = _THINK_RE.sub("", text)
    if "<think>" in text and "</think>" not in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


QWEN3_VERBOSE_PRONE_TASKS = {"trec", "passage_count", "passage_retrieval_en"}
QWEN3_VERBOSE_TASK_BUDGET = 200


def thinking_token_budget(model: str, base_max_new_tokens: int, task: str | None = None) -> int:
    if is_qwen3(model) and task in QWEN3_VERBOSE_PRONE_TASKS:
        return max(base_max_new_tokens, QWEN3_VERBOSE_TASK_BUDGET)
    return base_max_new_tokens


def assert_answers_are_clean(pipe, model: str, probe: str = "Beijing is the capital of") -> None:
    if not is_qwen3(model):
        return
    out = pipe(probe, question="Continue in one word.",
               max_new_tokens=thinking_token_budget(model, 16),
               **thinking_kwargs(model))["answer"]
    if "<think>" in out:
        raise RuntimeError(
            f"Qwen3 still emits <think> after enable_thinking=False; raw answer:\n{out!r}"
        )
