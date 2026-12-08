"""Checks for the prognostics path: schema validation, leak-free split, assessment."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from digital_twin import ASSETS, assess_asset, fit_prognostics, get_spec, load_asset_frame, split_frame
from digital_twin.assets import AssetSpec, EnergyRule

SPEC = AssetSpec(
    name="toy",
    train_file="toy.csv",
    test_file=None,
    features=("a", "b"),
    label_column="label",
    label_map={"ok": 0, "worn": 1, "broken": 2},
    actions={0: "monitor", 1: "inspect", 2: "repair"},
    rul_column="rul",
    group_column="run_id",
    energy=EnergyRule("power", "ref_power", 1, "excess power"),
)


def toy_frame() -> pd.DataFrame:
    rows = []
    for run in range(20):
        for step, label in enumerate(["ok", "worn", "broken"]):
            rows.append({"run_id": f"R{run}", "a": step + run * 0.01, "b": 10 - step, "label": label,
                         "rul": 2 - step, "power": 5 + step, "ref_power": 5})
    return pd.DataFrame(rows)


class PrognosticsTests(unittest.TestCase):
    def test_repo_datasets_match_specs(self):
        for spec in ASSETS.values():
            for name in filter(None, (spec.train_file, spec.test_file)):
                frame = load_asset_frame(spec, Path(__file__).parent.parent / "data" / name)
                self.assertEqual(set(frame["health"]), {0, 1, 2}, name)

    def test_loader_rejects_bad_schema_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "toy.csv")
            frame = toy_frame()
            frame.drop(columns="b").to_csv(path, sep=";", index=False)
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_asset_frame(SPEC, path)
            frame.loc[0, "label"] = "typo"
            frame["a"] = frame["a"].astype(object)
            frame.loc[1, "a"] = "N/A"
            frame.to_csv(path, sep=";", index=False)
            with self.assertRaisesRegex(ValueError, "unknown health labels"):
                load_asset_frame(SPEC, path)
            frame.loc[0, "label"] = "ok"
            frame.to_csv(path, sep=";", index=False)
            self.assertEqual(len(load_asset_frame(SPEC, path)), len(frame) - 1)

    def test_grouped_split_keeps_runs_whole_and_assessment(self):
        frame = toy_frame().assign(health=lambda d: d["label"].map(SPEC.label_map))
        train, test = split_frame(SPEC, frame, 0.25)
        self.assertFalse(set(train["run_id"]) & set(test["run_id"]))
        models, metrics, rul_eval = fit_prognostics(SPEC, train, test)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertIsNotNone(rul_eval)
        result = assess_asset(SPEC, models, {"a": 2, "b": 8, "power": 7, "ref_power": 5})
        self.assertEqual((result["health_state"], result["alert_level"]), ("Failure", "CRITICAL"))
        self.assertEqual(result["energy_loss_kw"], 2.0)
        self.assertGreaterEqual(result["rul_min"], 0)
        with self.assertRaisesRegex(ValueError, "missing features"):
            assess_asset(SPEC, models, {"a": 1})
        with self.assertRaisesRegex(ValueError, "finite"):
            assess_asset(SPEC, models, {"a": float("nan"), "b": 1})

    def test_separation_guard_rejects_leaks(self):
        from digital_twin.cli import check_separation
        frame = toy_frame()
        train, test = split_frame(SPEC, frame, 0.25)
        self.assertEqual(check_separation(SPEC, train, test)["shared_runs"], 0)
        with self.assertRaisesRegex(ValueError, "overlaps training"):
            check_separation(SPEC, train, pd.concat([test, train.head(1)]))

    def test_unknown_spec(self):
        with self.assertRaisesRegex(ValueError, "Unknown prognostic asset"):
            get_spec("nope")


if __name__ == "__main__":
    unittest.main()
