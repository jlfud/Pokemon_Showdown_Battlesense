"""Tests for the paired statistics in the recommender ablation."""

from src.evaluation.ablation_test import METHODS, summarize


def _result(battle, matched, kind="move"):
    hits = {m: m in matched for m in METHODS}
    return {"battle_id": battle, "actual_type": kind, "top1": hits, "top3": hits, "deployed_pick_type": "move"}


def test_summarize_rates_and_paired_counts():
    results = [_result("a", {"deployed", "prior_only"}), _result("a", {"deployed"}),
               _result("b", {"prior_only"}), _result("c", {"deployed", "random"})]
    summary = summarize(results, boot=200)
    assert summary["decisions"] == 4 and summary["battles"] == 3
    methods = summary["top1"]["methods"]
    assert methods["deployed"]["rate"] == 0.75 and methods["prior_only"]["rate"] == 0.5
    low, high = methods["deployed"]["ci95_battle_bootstrap"]
    assert 0 <= low <= 0.75 <= high <= 1
    pair = summary["top1"]["pairs"]["deployed - prior_only"]
    assert pair["difference"] == 0.25
    assert (pair["only_first_matched"], pair["only_second_matched"]) == (2, 1)
    assert 0 < pair["mcnemar_exact_p"] <= 1


def test_summarize_empty_subgroup():
    assert summarize([]) == {"decisions": 0}
