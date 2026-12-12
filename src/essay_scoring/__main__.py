"""Train, evaluate, and use prompt-specific essay scoring models."""

import argparse
import csv
import hashlib
import json
import pickle
import statistics
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from essay_scoring.artifacts import matches_text_sha256, text_sha256
from essay_scoring.data import (
    DEFAULT_DATA_PATH,
    SCORE_RANGES,
    SPLIT_VERSION,
    create_manifest,
    load_asap,
    load_training_split,
    manifest_path,
    read_manifest,
)
from essay_scoring.metrics import clip_scores, evaluate_scores, round_scores


def _manifest_file(args: argparse.Namespace, essay_set: int) -> Path:
    return args.manifest or manifest_path(essay_set)


def prepare(args: argparse.Namespace) -> None:
    manifest, essays = create_manifest(args.data, args.essay_set, args.seed)
    target = _manifest_file(args, args.essay_set)
    rendered = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if target.exists() and target.read_text(encoding="utf-8") != rendered:
        raise ValueError(f"Refusing to replace a different frozen manifest: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8", newline="\n")

    by_id = {essay.essay_id: essay for essay in essays}
    train_essays = [by_id[essay_id] for essay_id in manifest["splits"]["train"]]
    lengths = sorted(len(essay.text.split()) for essay in train_essays)
    counts = Counter(essay.score for essay in train_essays)
    summary = {
        "essay_set": args.essay_set,
        "dataset_sha256": manifest["dataset_sha256"],
        "source_rows": manifest["audit"]["source_rows"],
        "clean_rows": len(essays),
        "statistics_scope": "train only; test labels excluded",
        "score_range": {"min": SCORE_RANGES[args.essay_set][0], "max": SCORE_RANGES[args.essay_set][1]},
        "observed_scores": {
            str(score): counts.get(score, 0)
            for score in range(SCORE_RANGES[args.essay_set][0], SCORE_RANGES[args.essay_set][1] + 1)
        },
        "word_count": {
            "min": lengths[0],
            "median": statistics.median(lengths),
            "mean": round(statistics.mean(lengths), 2),
            "p90": lengths[int(0.9 * (len(lengths) - 1))],
            "max": lengths[-1],
        },
        "split_counts": {name: len(ids) for name, ids in manifest["splits"].items()},
        "duplicate_text_across_splits": 0,
    }
    report_path = Path("data/analysis") / f"set-{args.essay_set}-summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(target), "summary": str(report_path), **summary}, indent=2))


def train(args: argparse.Namespace) -> None:
    if args.run_dir.exists():
        raise ValueError(f"Choose a new run directory. {args.run_dir} already exists.")

    manifest_file = _manifest_file(args, args.essay_set)
    split, fingerprint = load_training_split(args.data, manifest_file, args.essay_set)
    manifest_bytes = manifest_file.read_bytes()
    manifest = json.loads(manifest_bytes)
    if args.seed != manifest["seed"]:
        raise ValueError("Training seed must match the frozen split seed.")
    bounds = SCORE_RANGES[args.essay_set]
    validation = split["validation"]
    settings = {}
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    if args.model == "ridge":
        from essay_scoring.models.ridge import fit_ridge

        model = fit_ridge(split["train"])
        training_seconds = time.perf_counter() - start
        predicted = model.predict([essay.text for essay in validation]).tolist()
        metrics = evaluate_scores([essay.score for essay in validation], predicted, bounds)
        settings = {"ngram_range": [1, 2], "max_features": 30_000,
                    "feature_count": len(model.named_steps["tfidfvectorizer"].vocabulary_),
                    "ridge_parameters": model.named_steps["ridge"].get_params()}
    else:
        from essay_scoring.models.han import fit_han

        settings = {"epochs": args.epochs, "batch_size": args.batch_size}
        device = getattr(args, "device", None)
        device_kwargs = {"device": device} if device is not None else {}
        model, metrics = fit_han(split["train"], validation, bounds, seed=args.seed, **settings, **device_kwargs)
        training_seconds = time.perf_counter() - start
        settings = {**settings, **model["training"], **model["model_config"],
                    "max_sentences": model["max_sentences"], "max_words": model["max_words"]}
        from essay_scoring.models.han import predict_checkpoint

        if device is None:
            predicted = predict_checkpoint(model, [essay.text for essay in validation], bounds)
        else:
            from essay_scoring.models.han import HANPredictor

            predicted = HANPredictor(model, bounds, device=device).predict([essay.text for essay in validation])

    run = {
        "essay_set": args.essay_set,
        "model": args.model,
        "model_settings": settings,
        "seed": args.seed,
        "split_version": SPLIT_VERSION,
        "dataset_sha256": fingerprint,
        "manifest_sha256": text_sha256(manifest_file),
        "splits": manifest["splits"],
        "validation_metrics": metrics,
        "started_at_utc": started_at,
        "training_seconds": training_seconds,
        "training_time_scope": "fit, including per-epoch validation for HAN; excludes serialization/reload",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{name: version(name) for name in ("numpy", "scikit-learn", "torch")}},
        "test_content_and_labels_loaded": False,
    }

    args.run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.run_dir.parent, prefix=".essay-run-") as staging_dir:
        staging = Path(staging_dir)
        if args.model == "ridge":
            with (staging / "model.pkl").open("wb") as file:
                pickle.dump(model, file)
        else:
            import torch

            torch.save(model, staging / "model.pt")
            with (staging / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file, fieldnames=("epoch", "train_loss", "validation_mse", "validation_qwk"),
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(model["training"]["history"])
        reload_kwargs = {"device": args.device} if getattr(args, "device", None) is not None else {}
        reloaded = _predict(staging, run, [essay.text for essay in validation], **reload_kwargs)
        before = clip_scores(predicted, bounds)
        after = clip_scores(reloaded, bounds)
        max_delta = max(abs(a - b) for a, b in zip(before, after, strict=True))
        reloaded_metrics = evaluate_scores([essay.score for essay in validation], after, bounds)
        if any(
            not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
            for a, b in zip(before, after, strict=True)
        ):
            raise ValueError("Checkpoint reload changed validation predictions.")
        metrics = reloaded_metrics
        run["validation_metrics"] = metrics
        run["checkpoint_verification"] = {
            "validation_samples": len(after), "finite_and_in_range": True,
            "max_absolute_reload_difference": max_delta, "reloaded_validation_metrics": reloaded_metrics,
            "prediction_tolerance": {"relative": 1e-5, "absolute": 1e-6},
            "examples": [{"essay_id": essay.essay_id, "before": a, "after": b}
                         for essay, a, b in list(zip(validation, before, after, strict=True))[:5]],
            "checkpoint_sha256": hashlib.sha256(_model_file(staging, run).read_bytes()).hexdigest(),
        }
        (staging / "run.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        staging.rename(args.run_dir)

    print(json.dumps({"run_dir": str(args.run_dir), "validation_metrics": metrics,
                      "training_seconds": training_seconds, "reload_max_difference": max_delta}, indent=2))


def _read_run(run_dir: Path) -> dict:
    return json.loads((run_dir / "run.json").read_text(encoding="utf-8"))


def _model_file(run_dir: Path, run: dict) -> Path:
    return run_dir / ("model.pkl" if run["model"] == "ridge" else "model.pt")


def _selection_entry(run_dir: Path, manifest_file: Path) -> dict:
    """Bind a run to the frozen manifest without loading any essay content."""
    run = _read_run(run_dir)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    # Imported checkpoints may vary the training seed on the same frozen split.
    split_seed = run.get("split_seed", run.get("seed"))
    if (type(run.get("seed")) is not int or type(split_seed) is not int
            or ("split_seed" in run and run.get("model") != "han")):
        raise ValueError("Invalid training or split seed.")
    if (run.get("model") not in {"ridge", "han"}
            or run.get("essay_set") not in SCORE_RANGES
            or run.get("split_version") != SPLIT_VERSION
            or manifest.get("version") != SPLIT_VERSION
            or run["essay_set"] != manifest.get("essay_set")
            or split_seed != manifest.get("seed")
            or run.get("dataset_sha256") != manifest.get("dataset_sha256")
            or run.get("splits") != manifest.get("splits")
            or not matches_text_sha256(manifest_file, run.get("manifest_sha256"))):
        raise ValueError("Run and frozen manifest identities differ.")
    ids = manifest.get("splits", {})
    if set(ids) != {"train", "validation", "test"} or any(not group for group in ids.values()):
        raise ValueError("Invalid frozen split IDs.")
    all_ids = [i for group in ids.values() for i in group]
    if any(type(i) is not int for i in all_ids) or len(set(all_ids)) != len(all_ids):
        raise ValueError("Invalid or overlapping frozen split IDs.")
    metrics = run.get("validation_metrics", {})
    if (set(metrics) != {"qwk", "mse"}
            or not isinstance(metrics["mse"], (int, float))
            or not math.isfinite(metrics["mse"]) or metrics["mse"] < 0
            or (metrics["qwk"] is not None and (
                not isinstance(metrics["qwk"], (int, float))
                or not math.isfinite(metrics["qwk"]) or not -1 <= metrics["qwk"] <= 1))):
        raise ValueError("Invalid validation metrics.")
    checkpoint_sha256 = hashlib.sha256(_model_file(run_dir, run).read_bytes()).hexdigest()
    recorded = run.get("checkpoint_verification", {}).get("checkpoint_sha256")
    if recorded is not None and recorded != checkpoint_sha256:
        raise ValueError("Checkpoint differs from run metadata.")
    return {
        "essay_set": run["essay_set"], "split_version": run["split_version"],
        "dataset_sha256": run["dataset_sha256"],
        "manifest_sha256": text_sha256(manifest_file),
        "model": run["model"], "run_directory": run_dir.resolve().name,
        "validation_metrics": metrics,
        "run_sha256": text_sha256(run_dir / "run.json"),
        "model_sha256": checkpoint_sha256,
    }


def _read_selection(path: Path, manifest_file: Path) -> dict:
    """Fail closed on malformed, legacy, substituted or changed selections."""
    state = json.loads(path.read_text(encoding="utf-8"))
    shared = {"essay_set", "split_version", "dataset_sha256", "manifest_sha256"}
    if not isinstance(state, dict) or state.get("schema_version") != 2:
        raise ValueError("Legacy or invalid final selection; explicit reviewed migration is required.")
    if set(state) != shared | {"schema_version", "selections"}:
        raise ValueError("Invalid final selection schema.")
    entries = state["selections"]
    if not isinstance(entries, dict) or not entries or not set(entries) <= {"ridge", "han"}:
        raise ValueError("Invalid final model selections.")
    for model, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError("Invalid final model entry.")
        name = entry.get("run_directory")
        if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name:
            raise ValueError("Invalid selected run directory.")
        run_dir = path.parent / name
        if run_dir.resolve().parent != path.parent.resolve():
            raise ValueError("Selected run must remain in the selection directory.")
        current = _selection_entry(run_dir, manifest_file)
        note = entry.get("selection_note")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("Final selection requires a validation-based note.")
        current["selection_note"] = note
        # Preserve historical LF/CRLF hashes without rewriting the lock.
        for key, file in (("run_sha256", run_dir / "run.json"),
                          ("manifest_sha256", manifest_file)):
            if matches_text_sha256(file, entry.get(key)):
                current[key] = entry[key]
        if (entry != current or entry["model"] != model
                or any(entry[key] != state[key] for key in shared - {"manifest_sha256"})
                or not matches_text_sha256(manifest_file, state["manifest_sha256"])):
            raise ValueError("The selected run or checkpoint changed after finalization.")
    return state


def finalize(args: argparse.Namespace) -> None:
    """Lock one Ridge and one HAN run; preserve existing selections verbatim."""
    if not args.note.strip():
        raise ValueError("Final model selection needs a nonempty validation-based note.")
    run_dir = args.run_dir
    run = _read_run(run_dir)
    manifest_file = _manifest_file(args, run["essay_set"])
    entry = _selection_entry(run_dir, manifest_file)
    entry["selection_note"] = args.note
    path = run_dir.parent / "final-selection.json"
    shared = ("essay_set", "split_version", "dataset_sha256", "manifest_sha256")
    if path.exists():
        state = _read_selection(path, manifest_file)
        if (any(entry[key] != state[key] for key in shared if key != "manifest_sha256")
                or not matches_text_sha256(manifest_file, state["manifest_sha256"])):
            raise ValueError("Both selected models must use the same dataset and frozen manifest.")
        previous = state["selections"].get(run["model"])
        if previous is not None:
            for key in ("run_sha256", "manifest_sha256"):
                entry[key] = previous[key]
            if previous != entry:
                raise ValueError("A different final model or selection reason is already recorded.")
            print(json.dumps({"selection_file": str(path), "model": run["model"], "unchanged": True}))
            return
    else:
        state = {"schema_version": 2, **{key: entry[key] for key in shared}, "selections": {}}
    entry["manifest_sha256"] = state["manifest_sha256"]
    state["selections"][run["model"]] = entry
    # Stage the complete JSON so an interrupted write cannot leave a partial lock.
    with TemporaryDirectory(dir=path.parent, prefix=".final-selection-") as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        staged.replace(path)
    print(json.dumps({"selection_file": str(path), "essay_set": run["essay_set"], "model": run["model"]}, indent=2))


def _predict(run_dir: Path, run: dict, texts: list[str], *, device=None) -> list[float]:
    if run["model"] == "ridge":
        from essay_scoring.models.ridge import load_ridge

        model = load_ridge(run_dir / "model.pkl")
        return model.predict(texts).tolist()
    from essay_scoring.models.han import HANPredictor, predict_han

    if device is not None:
        return HANPredictor.from_path(
            run_dir / "model.pt", SCORE_RANGES[run["essay_set"]], device=device
        ).predict(texts)
    return predict_han(run_dir / "model.pt", texts, SCORE_RANGES[run["essay_set"]])


def evaluate(args: argparse.Namespace) -> None:
    if not args.final_model:
        raise ValueError("Test is sealed. Finalize both Ridge and HAN on validation before evaluation.")
    run = _read_run(args.run_dir)
    essay_set = run["essay_set"]
    manifest_file = _manifest_file(args, essay_set)
    selection_path = args.run_dir.parent / "final-selection.json"
    if not selection_path.exists():
        raise ValueError("Test is sealed: finalize both Ridge and HAN first.")
    selection = _read_selection(selection_path, manifest_file)
    if set(selection["selections"]) != {"ridge", "han"}:
        raise ValueError("Test is sealed: both Ridge and HAN must be finalized.")
    entry = selection["selections"].get(run["model"])
    if entry is None or args.run_dir.resolve() != (selection_path.parent / entry["run_directory"]).resolve():
        raise ValueError("This run is not finalized.")
    output = getattr(args, "output", None)
    if output is not None and output.exists():
        raise ValueError(f"Refusing to overwrite existing evaluation results: {output}")
    device = getattr(args, "device", None)
    if device not in (None, "cpu"):
        raise ValueError("Evaluation device must be cpu when explicitly specified.")
    # Hash bytes only: reject data substitution before parsing held-out content.
    fingerprint = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if fingerprint != selection["dataset_sha256"]:
        raise ValueError("Use the same ASAP TSV file used for training.")
    essays, fingerprint = load_asap(args.data, essay_set)
    split = read_manifest(manifest_file, essays, fingerprint, essay_set)

    test = split["test"]
    texts = [essay.text for essay in test]
    predicted = (_predict(args.run_dir, run, texts) if device is None else
                 _predict(args.run_dir, run, texts, device=device))
    bounds = SCORE_RANGES[essay_set]
    actual = [essay.score for essay in test]
    metrics = evaluate_scores(actual, predicted, bounds)
    result = {"essay_set": essay_set, "model": run["model"], "test_metrics": metrics}
    if output is not None:
        clipped = clip_scores(predicted, bounds)
        rounded = round_scores(clipped)
        if device is None and run["model"] == "han":
            from essay_scoring.models.han import training_device

            inference_device = str(training_device())
        else:
            inference_device = "cpu"
        saved = {
            **result, "run": args.run_dir.resolve().name,
            "score_range": {"min": bounds[0], "max": bounds[1]},
            "test_sample_count": len(test), "inference_device": inference_device,
            "inference_execution_count": 1, "checkpoint_load_count": 1,
            "artifact_sha256": {
                "dataset": fingerprint,
                "manifest": hashlib.sha256(manifest_file.read_bytes()).hexdigest(),
                "checkpoint": entry["model_sha256"],
                "run_metadata": hashlib.sha256((args.run_dir / "run.json").read_bytes()).hexdigest(),
                "final_selection": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
            },
            "environment": {
                "python": platform.python_version(), "platform": platform.platform(),
                **{name: version(name) for name in ("numpy", "scikit-learn", "scipy", "torch")},
            },
            "predictions": [
                {"essay_id": essay.essay_id, "actual_score": essay.score,
                 "predicted_score": score, "rounded_score": rounded_score}
                for essay, score, rounded_score in zip(test, clipped, rounded, strict=True)
            ],
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(saved, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


def predict(args: argparse.Namespace) -> None:
    text = args.essay_file.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("The essay file is empty.")

    run = _read_run(args.run_dir)
    if args.essay_set != run["essay_set"]:
        raise ValueError("Input essay set does not match the trained run.")
    predicted, = _predict(args.run_dir, run, [text])
    print(json.dumps(prediction_result(run, predicted), indent=2))


def prediction_result(run: dict, predicted: float) -> dict:
    """Use the same rubric clipping and response fields for the CLI and demo."""
    bounds = SCORE_RANGES[run["essay_set"]]
    clipped = clip_scores([predicted], bounds)
    return {
        "essay_set": run["essay_set"],
        "model": run["model"],
        "predicted_score": float(clipped[0]),
        "rounded_score": int(round_scores(clipped)[0]),
        "score_range": {"min": bounds[0], "max": bounds[1]},
    }


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m essay_scoring", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Audit labeled data and freeze a split manifest.")
    prepare_parser.add_argument("--essay-set", type=int, choices=SCORE_RANGES, required=True)
    prepare_parser.add_argument("--seed", type=int, default=42)
    prepare_parser.set_defaults(handler=prepare)
    train_parser = commands.add_parser("train", help="Fit a model and report validation metrics.")
    train_parser.add_argument("--essay-set", type=int, choices=SCORE_RANGES, required=True)
    train_parser.add_argument("--model", choices=("ridge", "han"), required=True)
    train_parser.add_argument("--seed", type=int, default=42, help="Split and training seed (default 42).")
    train_parser.add_argument("--device", choices=("cpu", "mps", "cuda"), help="HAN training/reload device; Ridge remains on CPU.")
    train_parser.add_argument("--epochs", type=_positive_int, default=5, help="HAN epochs (default 5).")
    train_parser.add_argument("--batch-size", type=_positive_int, default=16, help="HAN batch size (default 16).")
    train_parser.set_defaults(handler=train)

    evaluate_parser = commands.add_parser("evaluate", help="Score the held-out test split for a saved run.")
    evaluate_parser.add_argument("--final-model", action="store_true", help="Explicitly open test after model selection.")
    evaluate_parser.add_argument("--output", type=Path, help="Save metrics, identities and predictions as JSON; refuses overwrite.")
    evaluate_parser.add_argument("--device", choices=("cpu",), help="Explicit CPU inference; otherwise retain the model default.")
    evaluate_parser.set_defaults(handler=evaluate)

    finalize_parser = commands.add_parser("finalize", help="Freeze the validation-selected run before test evaluation.")
    finalize_parser.add_argument("--manifest", type=Path, help="Frozen split manifest path.")
    finalize_parser.add_argument("--note", required=True, help="Why this run was selected on validation.")
    finalize_parser.set_defaults(handler=finalize)

    predict_parser = commands.add_parser("predict", help="Score one UTF-8 essay file using a saved run.")
    predict_parser.add_argument("--essay-set", type=int, choices=SCORE_RANGES, required=True)
    predict_parser.add_argument("--essay-file", type=Path, required=True)
    predict_parser.set_defaults(handler=predict)

    for command in (prepare_parser, train_parser, evaluate_parser):
        command.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
        command.add_argument("--manifest", type=Path, help="Frozen split manifest path.")
    for command in (train_parser, evaluate_parser, finalize_parser, predict_parser):
        command.add_argument("--run-dir", type=Path, required=True)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
