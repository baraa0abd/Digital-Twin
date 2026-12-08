# Digital Twin

Predictive maintenance research for a master's project at **Universiti Teknologi Malaysia (UTM)**, using HYSYS simulation datasets for a heat exchanger and centrifugal pump.

This research prototype has two pipelines:

- **classify** (original): Random Forest health classifiers on the first HYSYS exports.
- **prognostics** (new): for each asset, a health classifier (Normal / Degradation / Failure), a remaining-useful-life (RUL) regressor, and a physics-based energy-loss figure, with leak-free evaluation.

“Anomaly detection” here means classification into known fault states. There is no live HYSYS connection, sensor service, equipment control, or unseen-anomaly detection.

## Features

- Loads semicolon-delimited Latin-1 CSV exports and normalizes HYSYS column headers.
- Cleans numeric values and percentage strings; validates schemas, labels, asset names, and empty datasets.
- Drops missing, nonnumeric, and infinite readings with a logged count; rejects unknown nonempty labels.
- Converts raw heat duty from kJ/h to kW; already canonical `DUTY_kW` data remains in kW.
- Trains independent Random Forest models with 100 trees, balanced class weights, seed 42, and a default 80/20 split.
- Uses stratification when class counts and split sizes allow it; warns and falls back otherwise.
- Reports accuracy, confusion matrix, precision, recall, F1 score, and per-class support.
- Plots heat exchanger UA/duty and pump efficiency/duty/temperature trends with health-state regions.
- Returns health class, label, alert level, diagnosis, and confidence for supplied measurement vectors.
- Validates inference vector dimensions, finite values, and model availability.
- Supports custom input/output directories, configurable test size, headless plotting, and debug tracebacks.
- Preserves the original script and legacy in-process training/inference functions.

## Setup and execution

Use Python 3.10 or later:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m digital_twin
```

Additional commands:

```bash
python digital_twin_predictive_maintenance.py
python -m digital_twin --data-dir . --output-dir outputs --test-size 0.2
python -m digital_twin --mode prognostics      # or: classify, all (default)
python -m digital_twin --prognostics-dir data
python -m digital_twin --debug
python -m unittest discover -s tests -v
```

The pipeline prints metrics and four demonstration predictions. It creates the output directory and saves `eda_heat_exchanger.png` and `eda_centrifugal_pump.png` there. Models remain in memory and are retrained on each run; model persistence is not implemented. Invalid data/configuration yields CLI exit code 2; `--debug` exposes full tracebacks.

## Datasets and units

| Asset | CSV lookup order | Health labels |
| --- | --- | --- |
| `heat_exchanger` | `heat_exchanger_final.csv`, then `heat XchangerOrg.csv` | Normal (0), Fouling (1), Failure (2) |
| `centrifugal_pump` | `pump_data.csv`, then `PUMP READINGSORG..csv` | Normal (0), Degradation (1), Failure (2) |

The Excel files `heat XchangerOrghh.xlsx` and `PUMP READINGSORG._hh.xlsx` are retained as research source artifacts; the loader reads CSV only. Inputs require `Time_Step`, `Target_Status`, and the asset features. Raw HYSYS headers are accepted as aliases; canonical files use the same separator and encoding.

Inference vectors must follow this order:

| Asset | Feature order | Units |
| --- | --- | --- |
| Heat exchanger | `Mass_Flow`, `ACTUAL_UA`, `DUTY_kW` | kg/h, kJ/(°C·h), kW |
| Pump | `Inlet_Mass_Flow`, `Pump_Efficiency`, `Pump_Duty_kW`, `Outlet_Temp_C` | kg/h, percentage points, kW, °C |

**Migration:** older code used raw kJ/h values under `DUTY_kW`. New heat exchanger inference must receive kW (`kJ/h ÷ 3600`), and models must be retrained with the corrected loader. Pump efficiency 75 means 75%, not 0.75.

## Web app (for non-technical users)

```bash
python -m digital_twin.web            # then open http://localhost:8000
python -m digital_twin.web --port 8080
```

At startup it trains every model on its training split; nothing from the test split is used for learning. The page has three steps: choose equipment, pick a real held-out example (Running well / Needs attention soon / Act now) or edit the readings, and press **Check health**. The answer is plain language: a traffic-light status (colour, icon and words), time left before the performance limit, energy being wasted (kW and kWh/day), how sure the model is, and what to do. A "How reliable is this?" panel shows the accuracy on unseen cases.

Backend: `digital_twin/web.py` (Python standard library only, local-only on 127.0.0.1 and ::1). `GET /api/assets` lists equipment, inputs, examples and quality. `POST /api/assess` takes `{"asset": "...", "reading": {...}}` and returns the assessment, or a 400 with a plain message. Frontend: `digital_twin/static/index.html` (no build step, no external assets).

## Prognostics datasets (`data/`)

| Spec | Train file | Test strategy | Label → health | RUL target | Energy loss (kW) |
| --- | --- | --- | --- | --- | --- |
| `hx_prognostics` | `hx_synthetic_train.csv` (400 synthetic runs) | independent `hx_hysys_test.csv` (591 HYSYS runs): sim-to-HYSYS transfer | `hx_class` normal/fouling/failure | `simulated_rul_to_limit_min` | `baseline_duty_kw − hx_cold_duty_kw` |
| `pump_prognostics` | `pump_hysys.csv` (625 HYSYS runs) | 20% of **whole runs** held out (`GroupShuffleSplit` on `run_id`) | `pump_class` no/weak/severe leakage | `simulated_time_to_performance_limit_min` | `shaft_power_kw − healthy_reference_shaft_power_kw` |
| `pump_uci_leakage` | `pump_uci.csv` (2205 measured UCI hydraulic-rig cycles) | stratified 20% random split | `pump_leakage_class` | — | — |

Features are measurable sensor values plus a twin-computed health indicator (`duty_retained_pct`, `excess_shaft_power_pct`). Simulation inputs (e.g. `adiabatic_efficiency_pct`), labels, thresholds, and RUL-derived columns are excluded. Rows where the performance limit was never observed keep a missing RUL and are left out of RUL training and scoring only.

Source provenance: the downloads `last versonm all HX Cses.csv` and `last verson Pump_Normal_Degradation_Failure.csv` hold the same rows as `hx_hysys_test.csv` / `pump_hysys.csv` with fewer columns, so they are not duplicated here. The per-case HYSYS workbooks (`HX_1..3_*.xlsx`, `Pump_1..3_*.xlsx`, 5–253 MB) exceed GitHub's 100 MB file limit and are kept outside the repository.

Each run writes `outputs/prognostics_metrics.json` (accuracy, macro F1, confusion matrix, RUL MAE/RMSE/R²) and `outputs/rul_<spec>.png`.

## Python API

```python
from digital_twin import load_and_preprocess, train_random_forest, evaluate_asset_health

frame = load_and_preprocess("heat_exchanger")
model, x_train, x_test, y_train, y_test = train_random_forest(frame, "heat_exchanger")
models = {"heat_exchanger": model}
result = evaluate_asset_health("heat_exchanger", [2500, 5200, 518000 / 3600], models)
print(result)
```

Prognostics API (readings are named, so column order cannot be mixed up):

```python
from pathlib import Path
from digital_twin import get_spec, load_asset_frame, split_frame, fit_prognostics, assess_asset

spec = get_spec("pump_prognostics")
frame = load_asset_frame(spec, Path("data") / spec.train_file)
train, test = split_frame(spec, frame, 0.2)
models, metrics, _ = fit_prognostics(spec, train, test)
print(assess_asset(spec, models, test.iloc[0].to_dict()))
# {'health_state': ..., 'alert_level': ..., 'confidence': ..., 'rul_min': ..., 'energy_loss_kw': ..., 'action': ...}
```

Results contain `asset_type`, `predicted_class`, `predicted_label`, `alert_level` (INFO/WARNING/CRITICAL), `diagnosis`, and `confidence`. Confidence is the maximum class probability rounded to four decimals; it is not calibrated reliability. Predictions and diagnosis text are research advice requiring engineering validation before operational action.

## Architecture and debugging

```text
digital_twin/
  assets.py          Domain: prognostic AssetSpecs, health states, actions, energy rules (no I/O)
  config.py          Legacy asset schemas, labels, dataset paths, seed
  data.py            CSV adapters, cleaning, schema/unit validation
  training.py        Model training, leak-free splits, evaluation
  inference.py       Health/RUL/energy assessment using explicitly supplied models
  visualization.py   Degradation and RUL plots
  cli.py             Application orchestration and arguments
  web.py             Web API adapter + plain-language copy
  static/index.html  Single-page frontend
  __main__.py        Package entry point
digital_twin_predictive_maintenance.py  Legacy compatibility adapter
tests/               Regression checks
```

Dependencies point inward: `cli` → `training`/`inference`/`visualization` → `data` → `assets`. Adding an asset means adding one `AssetSpec` to `assets.ASSETS` and its CSV to `data/`; no pipeline code changes. Responsibilities are separated into small modules. The core inference function takes models explicitly; only the legacy adapter retains a global `TRAINED_MODELS` registry. Imports do not train models or read datasets. Training returns the model and split arrays; `run_pipeline()` returns model and metric dictionaries. Debug the responsible stage module and use `--debug` for tracebacks.

## Research limitations

Prognostics: near-perfect classification and pump RUL scores (pump RUL MAE ≈ 0) are a property of the datasets, not evidence of real-plant skill. Health labels and RUL are threshold rules on retained duty / excess shaft power over a fixed time grid, so a model given that indicator can recover them almost exactly. The more informative result is HX RUL transfer from synthetic training to HYSYS testing (MAE ≈ 0.85 min, R² ≈ 0.88). For the thesis, report an ablation without the health-indicator feature and validate on measured plant data. UCI cycles are split randomly; a chronological split is stricter.

A random split measures performance within these simulations. Adjacent time steps may occur in both training and testing; high accuracy does not demonstrate future-time or real-plant generalization. Thesis experiments should compare chronological and independent-scenario validation, report dataset provenance and class counts, and examine imbalance and uncertainty. Small-class fallback splits can omit classes from training or testing; inspect warnings and support values.

Health shading spans each class's earliest/latest time step. Pump duty and temperature share a secondary axis despite different units, so the figure is an exploratory trend view. No thesis results, university endorsements, operational validation, or predictive lead times are claimed.

## Repository identity

Display title: **Digital Twin**. Intended GitHub slug: **Digital-Twin**, since repository names use hyphens rather than spaces. A local folder/README rename does not rename the GitHub repository.
