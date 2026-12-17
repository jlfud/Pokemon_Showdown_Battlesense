"""Final held-out evaluation: score every saved model on the test split.

Nothing here trains or tunes anything.  Each model is loaded from ``models/``
as trained (on the training split, tuned on validation) and scored on both the
validation and the test split, so every test number sits next to a validation
number from the same model and the same code.  Run it once, after development
has stopped:

    python -m src.evaluation.evaluate_test

To score only test battles that no earlier evaluation has seen, pass the
earlier run's test file; its battles are left out of the test split:

    python -m src.evaluation.evaluate_test --data-dir data/processed_50k_hist \
        --exclude-battles data/processed/test.jsonl --results-dir results/final

Models it expects (train them first if missing):

    v1_preprocessor.joblib, v1_action_type_model.json   src.models.train_stage1
    v1_specific_action_baseline.json                    src.models.train_specific_baselines
    v1_logreg_model.joblib                              src.models.train_logreg
    v1_rf_model.joblib                                  src.models.train_rf
    v2_ranker_model.json, v2_ranker_tables.json,
    v2_ranker_metadata.json                             src.models.train_ranker
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from xgboost import XGBClassifier

from src.evaluation import evaluate_recommender, evaluate_stage2
from src.models.predict_ranker import RankerPredictor
from src.models.train_ranker import build_matrix, group_probabilities
from src.models.train_ranker import evaluate as evaluate_ranker
from src.models.train_stage1 import IGNORED_COLUMNS
from src.models.train_stage1 import evaluate as evaluate_action_type

SPLITS = ("validation", "test")
SPLIT_FILES = {"validation": "val.jsonl", "test": "test.jsonl"}


def _action_type_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    report = metrics["classification_report"]
    return {
        "accuracy": round(metrics["accuracy"], 4),
        "balanced_accuracy": round(metrics["balanced_accuracy"], 4),
        "switch_recall": round(report["switch"]["recall"], 4),
        "switch_precision": round(report["switch"]["precision"], 4),
        "confusion_matrix": metrics["confusion_matrix"],
    }


def action_type_models(frames: dict[str, pd.DataFrame], model_dir: Path) -> dict[str, Any]:
    """Move-versus-switch: majority class, XGBoost (Stage 1), logistic regression, random forest."""
    preprocessor = joblib.load(model_dir / "v1_preprocessor.joblib")
    xgboost = XGBClassifier()
    xgboost.load_model(model_dir / "v1_action_type_model.json")
    pipelines = {
        "logistic_regression": joblib.load(model_dir / "v1_logreg_model.joblib"),
        "random_forest": joblib.load(model_dir / "v1_rf_model.joblib"),
    }
    results: dict[str, Any] = {}
    for split, frame in frames.items():
        y_true = frame["label_action_type_id"].astype(int)
        features = frame.drop(columns=[c for c in IGNORED_COLUMNS if c in frame])
        predictions = {
            "majority_class": [0] * len(frame),  # "move" is the training majority
            "xgboost_stage1": xgboost.predict(preprocessor.transform(features)),
            **{name: pipeline.predict(frame) for name, pipeline in pipelines.items()},
        }
        results[split] = {
            "examples": len(frame),
            **{
                name: _action_type_summary(evaluate_action_type(y_true, predicted))
                for name, predicted in predictions.items()
            },
        }
    return results


def two_stage_model(data_dir: Path, model_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Stage 1 XGBoost combined with the specific-action frequency baseline."""
    results = {}
    with tempfile.TemporaryDirectory() as scratch:
        for split in SPLITS:
            if split == "test":
                output = output_dir / "metrics" / "stage2_test.json"
                errors = output_dir / "error_samples" / "stage2_test_errors.jsonl"
            else:
                output = Path(scratch) / "stage2_validation.json"
                errors = Path(scratch) / "stage2_validation_errors.jsonl"
            metrics = evaluate_stage2.evaluate(data_dir / SPLIT_FILES[split], model_dir, output, errors)
            results[split] = metrics["combined"]
    return results


def ranker_model(data_dir: Path, model_dir: Path) -> dict[str, Any]:
    """The v2 candidate ranker that the extension uses for opponent predictions."""
    predictor = RankerPredictor(model_dir)
    results = {}
    for split in SPLITS:
        data = build_matrix(
            data_dir / SPLIT_FILES[split], lambda row: predictor.tables, predictor.move_k, drop_uncovered=False
        )
        margins = predictor.model.predict(data["x"][:, predictor.columns], output_margin=True)
        probabilities = group_probabilities(margins, data["starts"], data["sizes"], predictor.temperature)
        results[split] = evaluate_ranker(probabilities, data)
    return results


def recommender(data_dir: Path, model_dir: Path, sample: int, seed: int) -> dict[str, Any]:
    """Agreement of the expected-value recommender with real player choices."""
    return {
        split: evaluate_recommender.evaluate(
            evaluate_recommender.load_rows(data_dir / SPLIT_FILES[split]), sample, seed, model_dir
        )
        for split in SPLITS
    }


def battle_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["battle_id"] for line in handle if line.strip()}


def without_battles(data_dir: Path, excluded: set[str], scratch: Path) -> tuple[Path, dict[str, int]]:
    """A copy of ``data_dir`` whose test split leaves out ``excluded`` battles (validation unchanged)."""
    (scratch / SPLIT_FILES["validation"]).symlink_to((data_dir / SPLIT_FILES["validation"]).resolve())
    kept_battles: set[str] = set()
    dropped_battles: set[str] = set()
    with (data_dir / SPLIT_FILES["test"]).open(encoding="utf-8") as source, (
        scratch / SPLIT_FILES["test"]
    ).open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            battle = json.loads(line)["battle_id"]
            if battle in excluded:
                dropped_battles.add(battle)
            else:
                kept_battles.add(battle)
                target.write(line)
    return scratch, {"test_battles_kept": len(kept_battles), "test_battles_excluded": len(dropped_battles)}


def _timed(label: str, function, *args) -> Any:
    start = time.perf_counter()
    print(f"[{label}] running...", flush=True)
    result = function(*args)
    print(f"[{label}] done in {time.perf_counter() - start:.0f}s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--recommender-sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--exclude-battles", type=Path, default=None,
        help="leave this file's battles out of the test split (e.g. an earlier run's test.jsonl)",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        exclusion = None
        if args.exclude_battles is not None:
            args.data_dir, exclusion = without_battles(args.data_dir, battle_ids(args.exclude_battles), Path(scratch))
            exclusion["excluded_from"] = str(args.exclude_battles)
            print(f"Test split: {exclusion}", flush=True)
        run(args, exclusion)


def run(args: argparse.Namespace, exclusion: dict[str, Any] | None) -> None:
    frames = {split: pd.read_json(args.data_dir / SPLIT_FILES[split], lines=True) for split in SPLITS}
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_set_evaluated": True,
        "notes": [
            "Final held-out evaluation, run once after development stopped.",
            "Every model was trained on the training split and tuned on validation only.",
            "Validation numbers are recomputed here from the same saved models for comparison.",
            f"Recommender agreement uses a random sample of {args.recommender_sample} decisions per split.",
        ],
        "action_type": _timed("action type", action_type_models, frames, args.model_dir),
        "two_stage": _timed("two-stage", two_stage_model, args.data_dir, args.model_dir, args.results_dir),
        "ranker_v2": _timed("v2 ranker", ranker_model, args.data_dir, args.model_dir),
        "recommender": _timed(
            "recommender", recommender, args.data_dir, args.model_dir, args.recommender_sample, args.seed
        ),
    }
    if exclusion is not None:
        report["test_split_exclusion"] = exclusion
    output = args.results_dir / "metrics" / "test_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
