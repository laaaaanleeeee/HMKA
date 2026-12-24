"""The API answers questions in parallel, but the models must not run so."""

import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

# The real reranker model is not needed here.
if "FlagEmbedding" not in sys.modules:
    sys.modules["FlagEmbedding"] = types.SimpleNamespace(FlagReranker=object)

from src.embedding.embedder import BGEEmbedder
from src.reranking import reranker as reranker_module
from src.reranking.reranker import BGEReranker


class OverlapDetector:
    """Stands in for a model and notices calls that run at the same time."""

    def __init__(self):
        self.guard = threading.Lock()
        self.calls = 0
        self.overlapped = False

    def run(self):
        if not self.guard.acquire(blocking=False):
            self.overlapped = True
            return
        time.sleep(0.02)
        self.calls += 1
        self.guard.release()


def run_in_parallel(function, times=6):
    with ThreadPoolExecutor(times) as executor:
        for future in [executor.submit(function) for _ in range(times)]:
            future.result()


def test_reranker_runs_one_call_at_a_time():
    detector = OverlapDetector()

    def compute_score(pairs, normalize):
        detector.run()
        return [1.0] * len(pairs)

    reranker = BGEReranker.__new__(BGEReranker)
    reranker.model = SimpleNamespace(compute_score=compute_score)
    run_in_parallel(lambda: reranker.rerank("Ho uống gì?", [{"text": "a"}]))

    assert not detector.overlapped
    assert detector.calls == 6


def test_reranker_is_usable_after_an_error():
    def fail(pairs, normalize):
        raise RuntimeError("CUDA out of memory")

    reranker = BGEReranker.__new__(BGEReranker)
    reranker.model = SimpleNamespace(compute_score=fail)

    with pytest.raises(RuntimeError):
        reranker.rerank("Ho uống gì?", [{"text": "a"}])

    reranker.model.compute_score = lambda pairs, normalize: [1.0]
    assert len(reranker.rerank("Ho uống gì?", [{"text": "a"}])) == 1


def test_embedder_runs_one_query_at_a_time():
    detector = OverlapDetector()
    embedder = BGEEmbedder.__new__(BGEEmbedder)
    embedder.model = SimpleNamespace(
        encode=lambda query, **options: detector.run()
    )
    run_in_parallel(lambda: embedder.encode_query("Ho uống gì?"))

    assert not detector.overlapped
    assert detector.calls == 6


def test_reranker_uses_small_batches(monkeypatch):
    options = {}
    monkeypatch.setattr(
        reranker_module,
        "FlagReranker",
        lambda name, **kwargs: options.update(kwargs),
    )
    BGEReranker()

    assert options["batch_size"] == 8
