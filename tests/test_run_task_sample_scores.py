import importlib.util
import pathlib

import pytest

_EXP = pathlib.Path(__file__).resolve().parents[1] / "extension" / "code" / "experiments"


@pytest.fixture(scope="module")
def rpva():
    spec = importlib.util.spec_from_file_location("run_perf_value_aware", _EXP / "run_perf_value_aware.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeTokenizer:
    chat_template = "unused"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class _FakePipe:

    def __init__(self, fail_at=()):
        self.tokenizer = _FakeTokenizer()
        self.fail_at = set(fail_at)
        self.calls = 0
        self.seen_kwargs = []

    def __call__(self, ctx, question=None, max_new_tokens=None, **kw):
        i = self.calls
        self.calls += 1
        self.seen_kwargs.append(kw)
        if i in self.fail_at:
            raise RuntimeError("boom")
        return {"answer": str(i + 1)}


def _patch(rpva, monkeypatch, n_samples):
    samples = [{"context": "c", "input": "q", "answers": ["x"]} for _ in range(n_samples)]
    monkeypatch.setattr(rpva, "load_task", lambda task, max_samples=None: iter(samples))
    monkeypatch.setattr(rpva, "score_sample", lambda ans, gold, task, classes=None: float(ans))


def test_run_task_returns_per_sample_scores_in_sample_order(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 4)
    score, budget, n, sample_scores = rpva.run_task(
        _FakePipe(), "mistral-test", "qasper", None, 4, 10000, "tmpl")
    assert sample_scores == [1.0, 2.0, 3.0, 4.0]
    assert score == pytest.approx(2.5)
    assert n == 4
    assert budget is None


def test_run_task_marks_errored_samples_as_none_without_shifting_alignment(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 4)
    score, _, n, sample_scores = rpva.run_task(
        _FakePipe(fail_at=[1]), "mistral-test", "qasper", None, 4, 10000, "tmpl", max_error_rate=0.5)
    assert sample_scores == [1.0, None, 3.0, 4.0]
    assert n == 3
    assert score == pytest.approx((1.0 + 3.0 + 4.0) / 3)


def test_run_task_tolerates_a_few_errors_under_the_default_rate(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 10)
    _, _, n, sample_scores = rpva.run_task(
        _FakePipe(fail_at=[3]), "mistral-test", "qasper", None, 10, 10000, "tmpl")
    assert n == 9 and sample_scores[3] is None


def test_run_task_passes_a_fresh_cache_per_sample_when_cache_factory_given(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 3)
    made = []

    def cache_factory():
        c = object()
        made.append(c)
        return c

    pipe = _FakePipe()
    rpva.run_task(pipe, "mistral-test", "qasper", None, 3, 10000, "tmpl", cache_factory=cache_factory)
    assert len(made) == 3
    assert [kw["cache"] for kw in pipe.seen_kwargs] == made


def test_run_task_omits_cache_kwarg_when_no_cache_factory_given(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 2)
    pipe = _FakePipe()
    rpva.run_task(pipe, "mistral-test", "qasper", None, 2, 10000, "tmpl")
    assert all("cache" not in kw for kw in pipe.seen_kwargs)


def test_run_task_aborts_instead_of_reporting_a_biased_mean_when_too_many_samples_error(rpva, monkeypatch):
    _patch(rpva, monkeypatch, 4)
    with pytest.raises(RuntimeError, match="error rate"):
        rpva.run_task(_FakePipe(fail_at=[0, 1, 2]), "mistral-test", "qasper", None, 4, 10000, "tmpl")


class _FakePipeWithBuggyRemoveAnswer:

    def _remove_answer_from_cache(self, cache, cache_seq_lengths):
        raise TypeError("tuple indices must be integers or slices, not tuple")


def test_patch_pipe_for_quantized_cache_disables_the_buggy_cleanup_step(rpva):
    pipe = _FakePipeWithBuggyRemoveAnswer()
    rpva.patch_pipe_for_quantized_cache(pipe)
    pipe._remove_answer_from_cache(object(), [1, 2, 3])


def test_patch_pipe_for_quantized_cache_only_touches_this_one_method(rpva):
    class Pipe:
        def _remove_answer_from_cache(self, cache, cache_seq_lengths):
            raise AssertionError("should be patched away")

        def other_method(self):
            return "unchanged"

    pipe = Pipe()
    rpva.patch_pipe_for_quantized_cache(pipe)
    assert pipe.other_method() == "unchanged"
