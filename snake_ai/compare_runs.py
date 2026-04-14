from __future__ import annotations

import argparse
import csv
from pathlib import Path


def load_eval_rows(run_dir: Path) -> list[dict]:
    eval_path = run_dir / "metrics" / "eval_metrics.csv"
    with eval_path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_run(run_dir: Path) -> dict:
    rows = load_eval_rows(run_dir)
    if not rows:
        raise ValueError(f"No eval rows found in {run_dir}")
    best = max(rows, key=lambda row: float(row["mean_score"]))
    last = rows[-1]
    return {
        "run": run_dir.name,
        "best_mean_score": float(best["mean_score"]),
        "best_max_score": int(best["max_score"]),
        "best_mean_survival": float(best["mean_survival_steps"]),
        "best_episode": int(best["episode"]),
        "last_mean_score": float(last["mean_score"]),
        "last_mean_survival": float(last["mean_survival_steps"]),
        "eval_points": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Snake RL runs by eval metrics.")
    parser.add_argument("run_dirs", nargs="+", help="Artifact run directories to compare")
    args = parser.parse_args()

    summaries = [summarize_run(Path(run_dir)) for run_dir in args.run_dirs]
    summaries.sort(key=lambda item: item["best_mean_score"], reverse=True)

    for summary in summaries:
        print(
            f"{summary['run']}: best_mean_score={summary['best_mean_score']:.3f} "
            f"best_max_score={summary['best_max_score']} "
            f"best_mean_survival={summary['best_mean_survival']:.2f} "
            f"best_episode={summary['best_episode']} "
            f"last_mean_score={summary['last_mean_score']:.3f} "
            f"last_mean_survival={summary['last_mean_survival']:.2f} "
            f"eval_points={summary['eval_points']}"
        )


if __name__ == "__main__":
    main()
