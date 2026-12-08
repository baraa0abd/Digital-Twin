"""Domain layer: declarative asset specifications for prognostics.

Pure data, no I/O or ML imports. Each spec says which columns are sensor
features, how raw labels map to health states, which column is the RUL target,
how to split without leakage, and how energy loss is computed from a reading.
"""
from dataclasses import dataclass

HEALTH_STATES = {0: "Normal", 1: "Degradation", 2: "Failure"}
ALERT_LEVELS = {0: "INFO", 1: "WARNING", 2: "CRITICAL"}


@dataclass(frozen=True)
class EnergyRule:
    """Energy loss (kW) = sign * (actual - reference), clipped at zero."""
    actual: str
    reference: str
    sign: int
    meaning: str


@dataclass(frozen=True)
class AssetSpec:
    name: str
    train_file: str
    test_file: str | None          # independent test set; None -> grouped split
    features: tuple[str, ...]
    label_column: str
    label_map: dict[str, int]      # raw label -> HEALTH_STATES code
    actions: dict[int, str]        # recommended action per health code
    rul_column: str | None = None  # minutes to performance limit
    group_column: str | None = None
    energy: EnergyRule | None = None


ASSETS = {
    spec.name: spec
    for spec in (
        AssetSpec(
            name="hx_prognostics",
            train_file="hx_synthetic_train.csv",
            test_file="hx_hysys_test.csv",  # sim-to-HYSYS transfer check
            features=(
                "hx_cold_inlet_temp_c", "hx_cold_outlet_temp_c", "hot_inlet_temp_c",
                "hx_hot_outlet_temp_c", "crude_mass_flow_kg_h", "hot_mass_flow_kg_h",
                "hx_cold_duty_kw", "duty_retained_pct",
            ),
            label_column="hx_class",
            label_map={"normal": 0, "fouling": 1, "failure": 2},
            actions={
                0: "Monitor matched duty",
                1: "Review heat recovery and assess cleaning",
                2: "Review low duty and evaluate cleaning recovery",
            },
            rul_column="simulated_rul_to_limit_min",
            group_column="run_id",
            energy=EnergyRule("hx_cold_duty_kw", "baseline_duty_kw", -1, "heat recovery lost"),
        ),
        AssetSpec(
            name="pump_prognostics",
            train_file="pump_hysys.csv",
            test_file=None,
            features=(
                "suction_temperature_c", "mass_flow_kg_h", "suction_pressure_kpa",
                "discharge_pressure_kpa", "discharge_temperature_c", "shaft_power_kw",
                "excess_shaft_power_pct",
            ),
            label_column="pump_class",
            label_map={"no_leakage": 0, "weak_leakage": 1, "severe_leakage": 2},
            actions={
                0: "Monitor matched shaft power",
                1: "Review pump operating point and condition",
                2: "Investigate sustained excess shaft power and assess recovery to baseline",
            },
            rul_column="simulated_time_to_performance_limit_min",
            group_column="run_id",
            energy=EnergyRule("shaft_power_kw", "healthy_reference_shaft_power_kw", 1, "excess shaft power"),
        ),
        AssetSpec(
            name="pump_uci_leakage",
            train_file="pump_uci.csv",
            test_file=None,
            features=tuple(
                f"{sensor}_{stat}_{unit}"
                for sensor, unit in (
                    ("ps1", "bar"), ("ps2", "bar"), ("ps3", "bar"), ("ps5", "bar"), ("ps6", "bar"),
                    ("eps1", "w"), ("fs1", "l_min"), ("fs2", "l_min"),
                    ("ts1", "c"), ("ts2", "c"), ("ts3", "c"), ("ts4", "c"), ("vs1", "mm_s"),
                )
                for stat in ("mean", "std", "min", "max")
            ),
            label_column="pump_leakage_class",
            label_map={"no_leakage": 0, "weak_leakage": 1, "severe_leakage": 2},
            actions={
                0: "No internal leakage indicated",
                1: "Weak internal leakage: schedule inspection",
                2: "Severe internal leakage: plan repair",
            },
        ),
    )
}


def get_spec(name: str) -> AssetSpec:
    if name not in ASSETS:
        raise ValueError(f"Unknown prognostic asset {name!r}. Choose from {list(ASSETS)}.")
    return ASSETS[name]
