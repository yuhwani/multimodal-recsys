"""검색 0/1/2 정답 셋 지표 (scripts.search_graded_eval) — NDCG@10 · Cohen's Kappa · CSV 집계. 서버 없이 돈다."""
import csv

import pytest

from scripts.search_graded_eval import FIELDS, QUERIES, blind, kappa, merge, ndcg, score


def test_query_set_size_and_unique():
    assert 50 <= len(QUERIES) <= 100 and len(set(QUERIES)) == len(QUERIES)    # 멘토: 50 ~ 100개


def test_ndcg_perfect_reversed_and_empty():
    assert ndcg([2, 2, 1, 0]) == pytest.approx(1.0)
    assert ndcg([0, 1, 2]) < 1.0
    assert ndcg([0, 0, 0]) == 0.0
    # 손 계산: [1, 2] → DCG = 1/log2(2) + 3/log2(3), IDCG = 3 + 1/log2(3)
    assert ndcg([1, 2]) == pytest.approx((1 + 3 / 1.5849625) / (3 + 1 / 1.5849625))


def test_kappa_perfect_chance_and_weighted():
    assert kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert kappa([], []) is None
    # 한쪽이 항상 같은 값이면 우연 일치만큼 → 0
    assert kappa([0, 1, 2, 0], [1, 1, 1, 1]) == pytest.approx(0.0)
    # 0↔2 불일치는 선형 가중에서 0↔1보다 크게 깎인다
    near = kappa([0, 1, 2, 2, 1, 0], [1, 1, 2, 2, 1, 0], weighted=True)
    far = kappa([0, 1, 2, 2, 1, 0], [2, 1, 2, 2, 1, 0], weighted=True)
    assert near > far


def test_score_reads_csv_and_agreement(tmp_path):
    p = tmp_path / "j.csv"
    rows = []
    for qi, q in ((1, "검은색 원피스"), (2, "샌들")):
        for rank, (ai, hu) in enumerate([(2, 2), (1, 2), (0, 0)], start=1):
            rows.append({**{f: "" for f in FIELDS}, "query_id": qi, "query": q, "rank": rank, "item_id": rank,
                         "ai_label": ai, "human_label": hu})
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    r = score(p, "ai_label")
    assert r["queries"] == 2 and r["rows_labeled"] == 6
    assert r["mean"]["mrr_rel2"] == 1.0 and r["mean"]["p@10_rel1"] == pytest.approx(0.2)
    ag = r["agreement_ai_vs_human"]
    assert ag["rows"] == 6 and ag["exact_agreement"] == pytest.approx(4 / 6, abs=1e-4)
    assert ag["confusion_ai_by_human"]["12"] == 2


def test_blind_sheet_hides_ai_label_and_merge_back(tmp_path):
    p, sheet = tmp_path / "j.csv", tmp_path / "s.csv"
    rows = [{**{f: "" for f in FIELDS}, "query_id": q, "query": f"q{q}", "rank": r, "item_id": r, "ai_label": 2}
            for q in (1, 2) for r in range(1, 11)]
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert blind(p, sheet, per_query=4) == 8
    with sheet.open(encoding="utf-8-sig") as f:
        srows = list(csv.DictReader(f))
    assert "ai_label" not in srows[0] and "notes" not in srows[0]
    for r in srows:
        r["human_label"] = "1"
    with sheet.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    assert merge(p, sheet) == 8
    assert score(p)["agreement_ai_vs_human"]["rows"] == 8
