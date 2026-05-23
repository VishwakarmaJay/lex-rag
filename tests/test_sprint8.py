"""
LexRAG - Sprint 8 Test Suite
Tests for the evaluation harness (offline, no models). The Streamlit UI was
replaced by a React/TypeScript frontend, so the old presenter tests are gone.

Run with:
    pytest tests/test_sprint8.py -v --tb=short
"""

from evaluation import run_eval as ev


GOLDEN = [
    {"id": "a", "query": "q1", "expected_sections": ["302"], "act_short": "IPC", "act_year": "1860"},
    {"id": "b", "query": "q2", "expected_sections": ["326"], "act_short": "IPC", "act_year": "1860"},
    {"id": "c", "query": "q3", "expected_sections": ["999"], "act_short": "IPC", "act_year": "1860"},
]


def fake_runner(query, act_short, act_year, top_k):
    # 302 ranked first; 326 present but rank 3; 999 never retrieved.
    return (["302", "300", "326"], [], 1.5)


class TestEvalHarness:
    def test_evaluate_item_top1_top3(self):
        r = ev.evaluate_item(GOLDEN[0], fake_runner)   # expected 302, rank 1
        assert r["top1"] is True and r["top3"] is True
        r = ev.evaluate_item(GOLDEN[1], fake_runner)   # expected 326, rank 3
        assert r["top1"] is False and r["top3"] is True
        r = ev.evaluate_item(GOLDEN[2], fake_runner)   # expected 999, absent
        assert r["top1"] is False and r["top3"] is False

    def test_hallucination_flag(self):
        def halluc_runner(q, a, y, k):
            return (["302"], ["302A"], 1.0)
        r = ev.evaluate_item(GOLDEN[0], halluc_runner)
        assert r["hallucinated"] is True

    def test_aggregate_ranges(self):
        report = ev.run_eval(GOLDEN, fake_runner, top_k=5)
        m = report["metrics"]
        for key in ("top1_accuracy", "top3_accuracy", "hallucination_rate"):
            assert 0.0 <= m[key] <= 1.0
        assert m["n"] == 3
        assert m["top3_accuracy"] == round(2 / 3, 3)

    def test_percentile(self):
        assert ev._percentile([1, 2, 3, 4, 5], 0.95) == 5
        assert ev._percentile([], 0.95) == 0.0

    def test_format_table_runs(self):
        report = ev.run_eval(GOLDEN, fake_runner)
        out = ev.format_table(report)
        assert "LexRAG Evaluation" in out and "top1" in out
