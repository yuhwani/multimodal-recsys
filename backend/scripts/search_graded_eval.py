"""검색 품질 평가 — 0/1/2 관련도 정답 셋 · NDCG@10 · Cohen's Kappa (멘토 피드백 5).

질의 60개(recsys/search_eval.py의 40개 + 색 · 소재 · 가격 표현 20개)마다 실제 검색 API 상위 10개를 내보내고,
AI 판정(ai_label)과 사람 판정(human_label)을 같은 CSV에 채운 뒤 지표를 계산한다. 표준 라이브러리만 쓴다 (호스트 실행).

관련도 기준 (판정 가이드, docs/project/검색.md "0/1/2 정답 셋")
  2 = 질의의 상품 종류가 맞고, 질의에 쓴 속성(색 · 소재 · 무늬 · 대상 · 가격 조건)도 모두 맞음
  1 = 종류는 맞지만 속성이 일부 다름, 또는 종류가 아주 가까운 대체품 (예: 청자켓 → 데님 셔츠 재킷)
  0 = 종류가 다름 (예: 원피스 질의에 블라우스), 또는 판단할 정보가 없음

  python backend/scripts/search_graded_eval.py export --base http://localhost:8000 --out data/search_judgments.csv
  python backend/scripts/search_graded_eval.py blind --csv data/search_judgments.csv --out human_sheet.csv [--per-query 4]
      → 사람 판정용 시트 (ai_label · notes 열을 뺌, 질의마다 per-query개를 고르게 뽑음; 생략하면 전부)
  python backend/scripts/search_graded_eval.py merge --csv data/search_judgments.csv --sheet human_sheet.csv
      → 시트의 human_label을 (query_id, rank)로 원본에 합침
  python backend/scripts/search_graded_eval.py score --csv data/search_judgments.csv [--label ai_label|human_label]

지표
  NDCG@10: gain = 2^rel − 1, 이상적 순위 = 같은 10개를 관련도 순으로 (판정한 상품 안에서의 순위 품질 — 전체 관련 상품 집합을
           모르므로 Recall은 내지 않는다).  P@10(rel ≥ 1), P@10(rel = 2), MRR(첫 rel = 2).
  Cohen's Kappa: 두 판정이 모두 있는 행. 비가중 κ와 선형 가중 κ(0↔2 불일치를 0↔1보다 크게 침).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

QUERIES = [
    "검은색 원피스",
    "여름 꽃무늬 원피스",
    "흰색 티셔츠",
    "청자켓",
    "하이웨이스트 청바지",
    "남성 러닝화",
    "앵클 부츠",
    "샌들",
    "울 스웨터",
    "가디건",
    "후드티",
    "겨울 코트",
    "블레이저",
    "린넨 셔츠",
    "치마",
    "반바지",
    "요가 레깅스",
    "스포츠 브라",
    "수영복",
    "잠옷",
    "양말",
    "가죽 벨트",
    "야구 모자",
    "실크 스카프",
    "핸드백",
    "아동 티셔츠",
    "스트라이프 셔츠",
    "빨간 원피스",
    "체크 셔츠",
    "패딩 조끼",
    "와이드 팬츠",
    "트렌치코트",
    "카고 바지",
    "미니 원피스",
    "로퍼",
    "백팩",
    "버킷햇",
    "트위드 자켓",
    "벨벳 원피스",
    "코듀로이 바지",
    "네이비 블레이저",
    "베이지 트렌치코트",
    "회색 후드티",
    "검정 레깅스",
    "흰색 운동화",
    "갈색 가죽 부츠",
    "핑크 원피스",
    "데님 반바지",
    "니트 가디건",
    "줄무늬 티셔츠",
    "꽃무늬 블라우스",
    "린넨 바지",
    "오버핏 맨투맨",
    "남성 슬랙스",
    "여성 롱스커트",
    "아동 운동화",
    "5만원 이하 청바지",
    "10만원 이하 코트",
    "검정 백팩",
    "겨울 패딩"
]
FIELDS = ["query_id", "query", "rank", "item_id", "source", "title", "category", "price", "description",
          "ai_label", "human_label", "notes"]


def search(base: str, q: str, k: int = 10) -> list[dict]:
    data = urllib.parse.urlencode({"q": q, "k": k}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"{base}/search", data=data), timeout=120) as r:
        return json.loads(r.read())["items"]


def detail(base: str, item_id) -> dict:
    with urllib.request.urlopen(f"{base}/items/{item_id}", timeout=60) as r:
        return json.loads(r.read())


def export(base: str, out: Path, k: int = 10) -> int:
    rows = []
    for qi, q in enumerate(QUERIES, start=1):
        for rank, it in enumerate(search(base, q, k), start=1):
            d = detail(base, it["id"])                                   # 검색 응답에는 설명이 없어 상세에서 (판정 근거)
            rows.append({"query_id": qi, "query": q, "rank": rank, "item_id": it["id"],
                         "source": it.get("source", ""), "title": it.get("title", ""), "category": it.get("category", ""),
                         "price": it.get("price", ""), "description": (d.get("description") or "")[:300],
                         "ai_label": "", "human_label": "", "notes": ""})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def ndcg(labels: list[int], k: int = 10) -> float:
    dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(labels[:k]))
    ideal = sorted(labels, reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def kappa(a: list[int], b: list[int], weighted: bool = False) -> float | None:
    """Cohen's kappa (범주 0 · 1 · 2). weighted=True면 선형 가중."""
    if not a:
        return None
    cats = [0, 1, 2]
    n = len(a)
    w = (lambda i, j: abs(i - j) / 2) if weighted else (lambda i, j: float(i != j))
    obs = sum(w(x, y) for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    exp = sum(w(i, j) * pa[i] * pb[j] for i in cats for j in cats) / (n * n)
    return 1.0 if exp == 0 else 1 - obs / exp


def score(path: Path, label: str = "ai_label", k: int = 10) -> dict:
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_q = defaultdict(list)
    for r in rows:
        if r[label].strip() != "":
            by_q[(int(r["query_id"]), r["query"])].append((int(r["rank"]), int(r[label])))
    per = {}
    for (qi, q), lab in sorted(by_q.items()):
        lab = [x for _, x in sorted(lab)]
        first2 = next((i for i, x in enumerate(lab[:k]) if x == 2), None)
        per[q] = {"ndcg@10": ndcg(lab, k), "p@10_rel1": sum(x >= 1 for x in lab[:k]) / k,
                  "p@10_rel2": sum(x == 2 for x in lab[:k]) / k, "mrr_rel2": 1 / (first2 + 1) if first2 is not None else 0.0}
    mean = {m: round(sum(v[m] for v in per.values()) / len(per), 4) for m in ("ndcg@10", "p@10_rel1", "p@10_rel2", "mrr_rel2")} if per else {}
    both = [(int(r["ai_label"]), int(r["human_label"])) for r in rows
            if r["ai_label"].strip() != "" and r["human_label"].strip() != ""]
    a, b = [x for x, _ in both], [y for _, y in both]
    agree = {"rows": len(both), "exact_agreement": round(sum(x == y for x, y in both) / len(both), 4) if both else None,
             "kappa": None if not both else round(kappa(a, b), 4),
             "kappa_linear_weighted": None if not both else round(kappa(a, b, weighted=True), 4),
             "confusion_ai_by_human": {f"{i}{j}": sum(1 for x, y in both if x == i and y == j) for i in (0, 1, 2) for j in (0, 1, 2)}}
    dist = Counter(r[label] for r in rows if r[label].strip() != "")
    return {"label": label, "queries": len(per), "rows_labeled": sum(dist.values()), "label_distribution": dict(sorted(dist.items())),
            "mean": mean, "agreement_ai_vs_human": agree, "per_query": {q: {m: round(v, 4) for m, v in d.items()} for q, d in per.items()}}


def blind(path: Path, out: Path, per_query: int | None = None, seed: int = 42) -> int:
    import random
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if per_query:
        rng, by_q = random.Random(seed), defaultdict(list)
        for r in rows:
            by_q[r["query_id"]].append(r)
        rows = [r for q in by_q.values() for r in sorted(rng.sample(q, min(per_query, len(q))), key=lambda r: int(r["rank"]))]
    keep = [f for f in FIELDS if f not in ("ai_label", "notes")]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows([{**r, "human_label": ""} for r in rows])
    return len(rows)


def merge(path: Path, sheet: Path) -> int:
    with sheet.open(encoding="utf-8-sig") as f:
        lab = {(r["query_id"], r["rank"]): r["human_label"].strip() for r in csv.DictReader(f) if r["human_label"].strip() != ""}
    if any(v not in ("0", "1", "2") for v in lab.values()):
        raise ValueError("human_label은 0 · 1 · 2만")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if (r["query_id"], r["rank"]) in lab:
            r["human_label"] = lab[(r["query_id"], r["rank"])]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(lab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--base", default="http://localhost:8000")
    e.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("blind")
    b.add_argument("--csv", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--per-query", type=int)
    m = sub.add_parser("merge")
    m.add_argument("--csv", type=Path, required=True)
    m.add_argument("--sheet", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--csv", type=Path, required=True)
    s.add_argument("--label", default="ai_label", choices=["ai_label", "human_label"])
    s.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "export":
        print(f"{export(a.base, a.out)} rows → {a.out}")
    elif a.cmd == "blind":
        print(f"{blind(a.csv, a.out, a.per_query)} rows → {a.out}")
    elif a.cmd == "merge":
        print(f"{merge(a.csv, a.sheet)} human labels merged → {a.csv}")
    else:
        res = score(a.csv, a.label)
        text = json.dumps(res, ensure_ascii=False, indent=1)
        if a.out:
            a.out.write_text(text, encoding="utf-8")
        sys.stdout.buffer.write((json.dumps({k: v for k, v in res.items() if k != "per_query"}, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
