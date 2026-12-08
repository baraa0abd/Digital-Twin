"""Application orchestration and command-line configuration."""
import argparse
import json
import logging
from pathlib import Path
from .assets import ASSETS, HEALTH_STATES
from .config import BASE_DIR, FEATURE_COLUMNS
from .data import load_and_preprocess
from .training import train_random_forest, evaluate_model, fit_prognostics, load_split
from .inference import evaluate_asset_health, assess_asset
from .visualization import run_exploratory_analysis, plot_rul_predictions

def print_inference_demo(models) -> None:
    """Demonstrate live inference with representative sensor snapshots."""
    print("\n" + "=" * 72)
    print("  DIGITAL TWIN - Live Inference Demo")
    print("=" * 72)

    demo_readings = [
        (
            "heat_exchanger",
            [2500, 5200, 518000 / 3600],
            "Normal operating snapshot",
        ),
        (
            "heat_exchanger",
            [2500, 4600, 483000 / 3600],
            "Mid-fouling snapshot",
        ),
        (
            "centrifugal_pump",
            [2500, 75, 0.49, 25.14],
            "Healthy pump snapshot",
        ),
        (
            "centrifugal_pump",
            [2500, 45, 0.81, 25.5],
            "Degraded pump snapshot",
        ),
    ]

    for asset_type, features, scenario in demo_readings:
        result = evaluate_asset_health(asset_type, features, models)
        print(f"\n--- {scenario} ---")
        print(f"Asset:       {result['asset_type']}")
        print(f"Features:    {features}")
        print(f"Prediction:  {result['predicted_label']} (class {result['predicted_class']})")
        print(f"Confidence:  {result['confidence']:.2%}")
        print(f"Alert Level: {result['alert_level']}")
        print(f"Diagnosis:   {result['diagnosis']}")

def run_pipeline(data_dir: Path = BASE_DIR, output_dir: Path = BASE_DIR / "outputs", test_size: float = 0.2):
    """Load, plot, train, and evaluate each asset; return models and metrics."""
    frames = {asset: load_and_preprocess(asset, data_dir) for asset in FEATURE_COLUMNS}
    run_exploratory_analysis(frames["heat_exchanger"], frames["centrifugal_pump"], output_dir)
    models, metrics = {}, {}
    for asset, frame in frames.items():
        logging.info("%s: %d records; class counts %s", asset, len(frame), frame["Target_Status"].value_counts().to_dict())
        model, _, x_test, _, y_test = train_random_forest(frame, asset, test_size)
        models[asset] = model
        metrics[asset] = evaluate_model(model, x_test, y_test, asset)
    return models, metrics

def run_prognostics(data_dir: Path = BASE_DIR / "data", output_dir: Path = BASE_DIR / "outputs", test_size: float = 0.2):
    """Train/evaluate health + RUL models for every AssetSpec; save metrics and plots; return models and metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models, metrics = {}, {}
    for name, spec in ASSETS.items():
        train, test = load_split(spec, data_dir, test_size)
        split = check_separation(spec, train, test)
        splits_dir = output_dir / "splits"
        splits_dir.mkdir(exist_ok=True)
        train.to_csv(splits_dir / f"{name}_train.csv", sep=";", index=False)
        test.to_csv(splits_dir / f"{name}_test.csv", sep=";", index=False)
        models[name], metrics[name], rul_eval = fit_prognostics(spec, train, test)
        metrics[name]["split"] = split
        if rul_eval is not None:
            plot_rul_predictions(name, *rul_eval, output_dir / f"rul_{name}.png")
        print_prognostic_report(name, metrics[name])
        print_assessment_demo(spec, models[name], test)
    (output_dir / "prognostics_metrics.json").write_text(json.dumps(metrics, indent=2))
    return models, metrics


def check_separation(spec, train, test) -> dict:
    """Prove the test set is unseen: no shared runs and no identical feature rows. Raises if either leaks."""
    features = list(spec.features)
    seen = set(map(tuple, train[features].to_numpy()))
    shared_rows = sum(tuple(row) in seen for row in test[features].to_numpy())
    shared_runs = (
        len(set(train[spec.group_column]) & set(test[spec.group_column])) if spec.group_column else None
    )
    if shared_rows or shared_runs:
        raise ValueError(f"{spec.name}: test data overlaps training ({shared_runs} runs, {shared_rows} rows)")
    return {
        "strategy": "independent test file" if spec.test_file
        else "held-out whole runs" if spec.group_column else "stratified random rows",
        "train_runs": train[spec.group_column].nunique() if spec.group_column else None,
        "test_runs": test[spec.group_column].nunique() if spec.group_column else None,
        "shared_runs": shared_runs,
        "shared_feature_rows": shared_rows,
    }


def print_prognostic_report(name, m) -> None:
    s = m["split"]
    print("\n" + "=" * 72)
    print(f"  PROGNOSTICS - {name}  (train {m['train_rows']} rows, test {m['test_rows']} rows)")
    print("=" * 72)
    runs = f", runs train/test {s['train_runs']}/{s['test_runs']}, shared runs {s['shared_runs']}" if s["train_runs"] else ""
    print(f"Split: {s['strategy']}{runs}, shared feature rows {s['shared_feature_rows']} -> test data unseen")
    print(f"Health accuracy: {m['accuracy']:.4f}   macro F1: {m['macro_f1']:.4f}")
    print(f"Confusion matrix {list(HEALTH_STATES.values())}: {m['confusion_matrix']}")
    print(m["classification_report"])
    if "rul" in m:
        r = m["rul"]
        print(f"RUL ({r['rows']} rows): MAE {r['mae_min']:.3f} min  RMSE {r['rmse_min']:.3f} min  R2 {r['r2']:.4f}")


def print_assessment_demo(spec, models, test) -> None:
    """Assess one real held-out reading per health state."""
    for code in sorted(test["health"].unique()):
        reading = test[test["health"] == code].iloc[0].to_dict()
        result = assess_asset(spec, models, reading)
        print(f"  actual {HEALTH_STATES[code]:<11} -> {result['health_state']:<11} "
              f"[{result['alert_level']}] conf {result['confidence']:.2f} "
              f"RUL {result['rul_min']} min, energy loss {result['energy_loss_kw']} kW: {result['action']}")


def main():
    parser = argparse.ArgumentParser(description="Digital Twin: asset health classification, RUL prognostics, and energy loss")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--prognostics-dir", type=Path, default=BASE_DIR / "data", help="Folder with prognostics CSVs")
    parser.add_argument("--mode", choices=["all", "classify", "prognostics"], default="all",
                        help="classify = legacy HYSYS classifiers; prognostics = health + RUL + energy models")
    parser.add_argument("--debug", action="store_true", help="Show debug logging and full error tracebacks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.mode in ("all", "classify"):
            models, _ = run_pipeline(args.data_dir, args.output_dir, args.test_size)
            print_inference_demo(models)
        if args.mode in ("all", "prognostics"):
            run_prognostics(args.prognostics_dir, args.output_dir, args.test_size)
    except (ValueError, FileNotFoundError) as error:
        if args.debug:
            raise
        parser.exit(2, f"Error: {error}\n")
