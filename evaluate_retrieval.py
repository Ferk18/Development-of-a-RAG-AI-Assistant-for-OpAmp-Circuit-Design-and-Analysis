"""Small, reproducible retrieval evaluation against expected source documents."""

import json
from pathlib import Path

from rag.retriever import retrieve_documents


CASES = [
    {"question": "What is the recommended supply voltage range and input common-mode range of the LM358?", "gold": ["LM358"]},
    {"question": "What is the input bias current and offset voltage of an LM741?", "gold": ["LM741"]},
    {"question": "Compare the LM324 family supply voltage limits and output swing behavior.", "gold": ["LM324"]},
    {"question": "What are the input impedance and bandwidth characteristics of a TL081?", "gold": ["TL081"]},
    {"question": "Explain the ideal op amp assumptions and the virtual short concept.", "gold": ["OpAmps_for_eveyone", "HANDBOOK", "THE OP AMP"]},
    {"question": "How should an op amp be analyzed when negative feedback is present?", "gold": ["OpAmps_for_eveyone", "HANDBOOK", "THE OP AMP"]},
    {"question": "Why can an amplifier output saturate and what should be checked?", "gold": ["HANDBOOK", "THE OP AMP", "OpAmps_for_eveyone"]},
    {"question": "What is the difference between inverting and non-inverting amplifier gain?", "gold": ["OpAmps_for_eveyone", "HANDBOOK", "THE OP AMP"]},
]


def main():
    rows = []
    for case in CASES:
        results = retrieve_documents(case["question"], top_k=5)
        ranks = [index for index, item in enumerate(results, start=1)
                 if any(gold.casefold() in item["source"].casefold() for gold in case["gold"])]
        rows.append({
            "question": case["question"],
            "expected_sources": case["gold"],
            "retrieved_sources": [f"{item['source']} p.{item['page']}" for item in results],
            "hit_at_5": bool(ranks),
            "reciprocal_rank": 1 / min(ranks) if ranks else 0.0,
        })

    hit_rate = sum(row["hit_at_5"] for row in rows) / len(rows)
    mrr = sum(row["reciprocal_rank"] for row in rows) / len(rows)
    report = {
        "collection": "circuit_doctor_knowledge",
        "questions": len(rows),
        "baseline_without_retrieval": {"hit_at_5": 0.0, "mrr": 0.0, "note": "No documents are retrieved in baseline mode by definition."},
        "rag": {"hit_at_5": hit_rate, "mrr": mrr, "top_k": 5},
        "cases": rows,
        "limitations": "Source hit rate checks retrieval against expected filenames; it does not assess answer correctness, citation entailment, or model quality. Review generated baseline/RAG answers with a human rubric.",
    }
    output = Path(__file__).resolve().parent / "evaluation_results.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RAG Recall@5/source hit rate: {hit_rate:.1%}; MRR: {mrr:.3f} ({len(rows)} queries)")
    print(f"Baseline retrieval hit rate: 0% by definition. Report: {output}")
    for row in rows:
        print(f"{'HIT ' if row['hit_at_5'] else 'MISS'} {row['question']}")


if __name__ == "__main__":
    main()
