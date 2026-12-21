"""Калибровка порога на отдельной выборке и замер трёх режимов поиска."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from qdrant_client import QdrantClient

from context_search.encoder import E5Encoder
from context_search.search import MODES, Chunk, ContextSearch


HERE = Path(__file__).resolve().parent
KNOWLEDGE = HERE.parent / "context_search/knowledge.json"
STATUSES = ("ok", "no_match", "needs_clarification", "needs_handoff")
TOP_K = 3


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    query: str
    expected_status: str
    expected_ids: list[str]


def load_cases(path: Path, known_ids: set[str]) -> list[Case]:
    cases = [Case(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError(f"{path}: нужны уникальные идентификаторы случаев")
    for case in cases:
        if case.expected_status not in STATUSES or bool(case.expected_ids) != (case.expected_status == "ok"):
            raise ValueError(f"{case.id}: эталонные фрагменты должны быть только у статуса ok")
        if len(set(case.expected_ids)) != len(case.expected_ids) or not set(case.expected_ids) <= known_ids:
            raise ValueError(f"{case.id}: повторный или неизвестный ID фрагмента")
    return cases


def calibrate(search: ContextSearch, cases: list[Case], vectors: list[list[float]]) -> dict:
    examples = []
    for case, vector in zip(cases, vectors, strict=True):
        result = search.get_salon_context(case.query, mode="dense", min_dense_score=-1, query_vector=vector)
        examples.append((case.expected_status, result.status, result.best_dense_score))

    def score_threshold(threshold: float) -> tuple[float, int]:
        correct = Counter()
        false_accepts = 0
        totals = Counter(expected for expected, _, _ in examples)
        for expected, status, score in examples:
            predicted = "no_match" if score is not None and score < threshold else status
            correct[expected] += int(expected == predicted)
            false_accepts += int(expected == "no_match" and predicted == "ok")
        return mean(correct[status] / totals[status] for status in totals), false_accepts

    thresholds = [i / 1000 for i in range(700, 901, 5)]
    scored = [(threshold, *score_threshold(threshold)) for threshold in thresholds]
    threshold, macro_accuracy, false_accepts = max(scored, key=lambda row: (row[1], -row[2], -row[0]))
    return {
        "threshold": threshold,
        "cases": len(cases),
        "macro_status_accuracy": round(macro_accuracy, 4),
        "false_accepts": false_accepts,
    }


def evaluate(search: ContextSearch, cases: list[Case], vectors: list[list[float]], threshold: float) -> list[dict]:
    rows = []
    for case, vector in zip(cases, vectors, strict=True):
        expected = set(case.expected_ids)
        for mode in MODES:
            result = search.get_salon_context(
                case.query, mode=mode, top_k=TOP_K, min_dense_score=threshold, query_vector=vector
            )
            returned = [chunk.chunk_id for chunk in result.chunks]
            relevant = len(expected.intersection(returned))
            rows.append({
                "id": case.id,
                "category": case.category,
                "mode": mode,
                "query": case.query,
                "expected_status": case.expected_status,
                "predicted_status": result.status,
                "reason": result.reason,
                "expected_ids": case.expected_ids,
                "returned_ids": returned,
                "dense_score": round(result.best_dense_score, 5) if result.best_dense_score is not None else None,
                "pass": case.expected_status == result.status and expected <= set(returned)
                and (case.expected_status == "ok" or not returned),
                "hit_at_3": int(relevant > 0) if expected else None,
                "recall_at_3": round(relevant / len(expected), 5) if expected else None,
                "context_precision": round(relevant / len(returned), 5) if returned and expected else 0 if expected else None,
            })
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        answerable = [row for row in mode_rows if row["expected_status"] == "ok"]
        statuses = {}
        for status in STATUSES:
            group = [row for row in mode_rows if row["expected_status"] == status]
            statuses[status] = {
                "total": len(group),
                "correct_status": sum(row["expected_status"] == row["predicted_status"] for row in group),
                "passed": sum(row["pass"] for row in group),
                "predicted": dict(Counter(row["predicted_status"] for row in group)),
            }
        summary[mode] = {
            "passed": sum(row["pass"] for row in mode_rows),
            "status_accuracy": round(mean(row["expected_status"] == row["predicted_status"] for row in mode_rows), 4),
            "hit_at_3": round(mean(row["hit_at_3"] for row in answerable), 4),
            "recall_at_3": round(mean(row["recall_at_3"] for row in answerable), 4),
            "context_precision": round(mean(row["context_precision"] for row in answerable), 4),
            "by_status": statuses,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    records = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    chunks = [Chunk(source="context_search/knowledge.json", **record) for record in records]
    known_ids = {chunk.chunk_id for chunk in chunks}
    development = load_cases(HERE / "calibration.jsonl", known_ids)
    test = load_cases(HERE / "test.jsonl", known_ids)
    if len(test) != 300 or set(case.query.casefold() for case in development) & set(case.query.casefold() for case in test):
        raise ValueError("Ожидаются 300 тестовых запросов без совпадений с калибровочной выборкой.")

    encoder = E5Encoder(args.model_dir)
    client = QdrantClient(":memory:")
    try:
        search = ContextSearch(client, encoder, chunks)
        calibration = calibrate(search, development, encoder.queries([case.query for case in development]))
        rows = evaluate(search, test, encoder.queries([case.query for case in test]), calibration["threshold"])
    finally:
        client.close()

    result = {
        "test_cases": len(test),
        "chunks": len(chunks),
        "k": TOP_K,
        "calibration": calibration,
        "modes": summarize(rows),
    }
    args.output_dir.mkdir(exist_ok=True, parents=True)
    (args.output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.output_dir / "results.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "expected_ids": " ".join(row["expected_ids"]), "returned_ids": " ".join(row["returned_ids"])})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
