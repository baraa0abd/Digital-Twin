"""Web adapter: a small JSON API plus one static page for non-technical users.

Run:  python -m digital_twin.web   then open http://127.0.0.1:8000
Stdlib only (http.server). Models are trained once at startup on the training
split; the page only ever shows held-out test cases as examples.
"""
import argparse
import json
import math
import os
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from .assets import ASSETS
from .config import BASE_DIR
from .inference import assess_asset
from .training import fit_prognostics, load_split

STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY_BYTES = 64_000

# Presentation copy: plain words for people who don't read sensor tags.
ASSET_COPY = {
    "hx_prognostics": ("Heat exchanger", "Warms crude oil with a hot stream. Dirt build-up (fouling) wastes heat."),
    "pump_prognostics": ("Process pump", "Moves liquid through the plant. Internal leaks make it work harder and waste power."),
    "pump_uci_leakage": ("Test-rig pump (real sensors)", "Measured on a real hydraulic test rig. Checks for internal leakage."),
}
STATUS_COPY = {
    0: ("Running well", "good", "No action needed right now."),
    1: ("Needs attention soon", "watch", "Performance is slipping. Plan a check before it gets worse."),
    2: ("Act now", "bad", "Performance is below the safe limit. Arrange maintenance."),
}
FEATURE_LABELS = {
    "hx_cold_inlet_temp_c": "Crude temperature in (°C)",
    "hx_cold_outlet_temp_c": "Crude temperature out (°C)",
    "hot_inlet_temp_c": "Hot stream temperature in (°C)",
    "hx_hot_outlet_temp_c": "Hot stream temperature out (°C)",
    "crude_mass_flow_kg_h": "Crude flow (kg/h)",
    "hot_mass_flow_kg_h": "Hot stream flow (kg/h)",
    "hx_cold_duty_kw": "Heat delivered now (kW)",
    "duty_retained_pct": "Heat delivered vs. when clean (%)",
    "baseline_duty_kw": "Heat delivered when clean (kW)",
    "suction_temperature_c": "Liquid temperature in (°C)",
    "mass_flow_kg_h": "Flow (kg/h)",
    "suction_pressure_kpa": "Pressure in (kPa)",
    "discharge_pressure_kpa": "Pressure out (kPa)",
    "discharge_temperature_c": "Liquid temperature out (°C)",
    "shaft_power_kw": "Power used now (kW)",
    "excess_shaft_power_pct": "Extra power vs. healthy (%)",
    "healthy_reference_shaft_power_kw": "Power used when healthy (kW)",
}


def build_state(data_dir: Path, test_size: float = 0.2) -> dict:
    """Train every asset once; keep models, display info, and held-out examples."""
    state = {}
    for name, spec in ASSETS.items():
        train, test = load_split(spec, data_dir, test_size)
        models, metrics, _ = fit_prognostics(spec, train, test)
        inputs = list(spec.features) + ([spec.energy.reference] if spec.energy else [])
        examples = []
        for code in sorted(test["health"].unique()):
            row = test[test["health"] == code].iloc[len(test[test["health"] == code]) // 2]
            examples.append({"label": STATUS_COPY[int(code)][0], "reading": {k: float(row[k]) for k in inputs}})
        title, description = ASSET_COPY[name]
        state[name] = {
            "spec": spec,
            "models": models,
            "public": {
                "id": name,
                "title": title,
                "description": description,
                "editable": len(spec.features) <= 12,  # 52 test-rig channels: examples only
                "inputs": [{"key": k, "label": FEATURE_LABELS.get(k, k)} for k in inputs],
                "examples": examples,
                "quality": {
                    "test_cases": metrics["test_rows"],
                    "correct_pct": round(metrics["accuracy"] * 100, 2),
                    "rul_error_min": round(metrics["rul"]["mae_min"], 2) if "rul" in metrics else None,
                },
            },
        }
    return state


def explain(result: dict) -> dict:
    """Add plain-language fields to an assess_asset result."""
    title, tone, summary = STATUS_COPY[result["health_code"]]
    loss = result["energy_loss_kw"]
    return {
        **result,
        "title": title,
        "tone": tone,
        "summary": summary,
        "sure_pct": round(result["confidence"] * 100),
        "energy_kwh_per_day": round(loss * 24, 1) if loss is not None else None,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, state: dict, **kwargs):
        self.state = state
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def _json(self, status: int, payload) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/assets":
            return self._json(200, [entry["public"] for entry in self.state.values()])
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/assess":
            return self._json(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Request body missing or too large")
            body = json.loads(self.rfile.read(length))
            entry = self.state.get(body.get("asset"))
            if entry is None:
                raise ValueError("Unknown equipment")
            reading = body.get("reading")
            if not isinstance(reading, dict):
                raise ValueError("Reading must be an object of values")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in reading.values()):
                raise ValueError("Every reading must be a normal number")
            reading = {k: float(v) for k, v in reading.items()}
            result = assess_asset(entry["spec"], entry["models"], reading)
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            return self._json(400, {"error": str(error)})
        return self._json(200, explain(result))

    def log_message(self, fmt, *args):  # keep the console quiet
        pass


def main():
    parser = argparse.ArgumentParser(description="Digital Twin web app")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data")
    args = parser.parse_args()
    print("Training models on the training split...")
    state = build_state(args.data_dir)
    handler = partial(Handler, state=state)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    # Browsers may resolve "localhost" to IPv6; also listen on ::1 (still local-only) when available.
    try:
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6
        threading.Thread(target=IPv6Server(("::1", args.port), handler).serve_forever, daemon=True).start()
    except OSError:
        pass
    print(f"Digital Twin ready: http://localhost:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
