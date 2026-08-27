from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from typing import List


class MissingColumnError(Exception):
    # Raised when a required column is missing form an input file
    pass


@dataclass
class PipelineConfig:
    raw_dir: Path
    out_dir: Path
    report_dir: Path
    students_col: List[str]

    students_col: List[str]
    results_col: List[str]
    schools_col: List[str]

    min_score: float = 0.0
    max_score: float = 20.0


def setup_logging() -> None:
    # Configure basic logging to the console
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s |  %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )


def validate_colums(df: pd.DataFrame, required: List[str], filename: str) -> None:
    # Raise MissigColumnError if any required column is absent.
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise MissingColumnError(
            f"File '{filename}' is missing required column(s): {','.join(missing)}"
        )


def load_csv(path: Path, required_cols: List[str]) -> pd.DataFrame:
    # Load a csv and validate its column.
    logging.info("Loading %s", path.name)
    df = pd.read_csv(path)
    validate_colums(df, required_cols, path.name)
    logging.info(" -> %d rows, %d columns", len(df), len(df.columns))
    return df


def parse_args() -> argparse.Namespace:
    # Parse command-Line arguments.
    parser = argparse.ArgumentParser(
        description="Bamenda School Performance Data Pipeline - Stage B"
    )
    parser.add_argument("--raw", type=Path, required=True, help="...")
    parser.add_argument("--out", type=Path, required=True, help="...")
    parser.add_argument("--report", type=Path, required=True, help="...")
    return parser.parse_args()


def run_pipeline(config: PipelineConfig) -> None:
    # orchestrate the ingestion steps
    logging.info("Starting pipeline")
    ...
    config.out_dir.mkdir(parents=True, exist_ok=True)
    config.report_dir.mkdir(parents=True, exist_ok=True)

    students = load_csv(config.raw_dir / "students.csv", config.students_col)
    results = load_csv(config.raw_dir / "results.csv", config.results_col)
    schools = load_csv(config.raw_dir / "schools.csv", config.schools_col)

    logging.info("All files loaded sucessfully ")
    logging.info("Pipeline fimished ")


def main() -> None:
    setup_logging()
    args = parse_args()

    config = PipelineConfig(
        raw_dir=args.raw,
        out_dir=args.out,
        report_dir=args.report,
        students_col=[
            "student_id", "school_id", "sex", "year_of_entry", "stream", "date_of_birth"
        ],
        results_col=[
            "student_id", "subject_code", "term", "score", "teacher_id"
        ],
        schools_col=[
            "school_id", "school_name", "division", "locality", "year_founded", "enrolment_capacity"
        ]
    )

    try:
        run_pipeline(config)
    except MissingColumnError as exc:
        logging.error("column validation failed: %s", exc)
        raise SystemExit(1) from exc
    except FileNotFoundError as exc:
        logging.error("File not found: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
