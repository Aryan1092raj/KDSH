import csv
from pathlib import Path
from typing import Dict, List


def write_results_csv(output_path: Path, results: List[Dict]) -> None:
    """
    Write results to CSV file in competition format.

    Args:
        output_path: Path to output CSV file
        results: List of dicts with keys {id, decision}
                 where decision is "consistent" or "contradict"

    Output format:
        id,decision
        95,consistent
        136,contradict
        ...

    All rows written sorted by id (deterministic).
    """
    output_path = Path("results.csv")

    if not results:
        raise ValueError("Results are empty")

    normalized: List[Dict] = []
    for row in results:
        try:
            row_id = int(row["id"])
        except Exception:
            raise ValueError("Invalid id value; must be castable to int")

        decision = row.get("decision")
        if decision not in {"consistent", "contradict"}:
            raise ValueError("Invalid decision value; must be 'consistent' or 'contradict'")

        normalized.append({"id": row_id, "decision": decision})

    normalized.sort(key=lambda r: r["id"])

    try:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["id", "decision"],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(normalized)
    except IOError as e:
        raise IOError(f"Failed to write results to {output_path}: {e}")
