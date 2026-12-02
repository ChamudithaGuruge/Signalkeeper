"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # ---- data -------------------------------------------------------------
    data_backend: str = os.getenv("SK_DATA_BACKEND", "csv")          # "csv" | "impala"
    data_dir: Path = Path(os.getenv("SK_DATA_DIR", ROOT / "data"))
    output_dir: Path = Path(os.getenv("SK_OUTPUT_DIR", ROOT / "outputs"))

    # Impala / Hive (CDP) connection, used only when data_backend == "impala"
    impala_host: str = os.getenv("SK_IMPALA_HOST", "")
    impala_port: int = int(os.getenv("SK_IMPALA_PORT", "21050"))
    impala_db: str = os.getenv("SK_IMPALA_DB", "network_ops")
    impala_auth: str = os.getenv("SK_IMPALA_AUTH", "GSSAPI")          # Kerberos on CDP

    # ---- on-prem LLM (any OpenAI-compatible server: vLLM, Ollama, TGI) ----
    llm_base_url: str = os.getenv("SK_LLM_BASE_URL", "")                # e.g. http://10.0.0.5:8000/v1
    llm_model: str = os.getenv("SK_LLM_MODEL", "qwen2.5-14b-instruct")
    llm_api_key: str = os.getenv("SK_LLM_API_KEY", "not-needed")
    llm_timeout_s: float = _f("SK_LLM_TIMEOUT_S", 60)

    # ---- battery model ----------------------------------------------------
    battery_voltage_v: float = _f("SK_BATTERY_V", 48.0)
    depth_of_discharge: float = _f("SK_DOD", 0.80)
    age_derate_per_year: float = _f("SK_AGE_DERATE", 0.08)              # 8 % capacity loss / year
    min_health: float = _f("SK_MIN_HEALTH", 0.10)
    weak_battery_health: float = _f("SK_WEAK_HEALTH", 0.60)
    prior_weight: float = _f("SK_PRIOR_WEIGHT", 1.0)                    # weight of age prior vs alarm evidence

    # ---- impact / ranking -------------------------------------------------
    critical_site_bonus_subs: float = _f("SK_CRITICAL_BONUS", 10_000)   # hospital etc. counted as N subscribers
    red_impact_threshold_subs: float = _f("SK_RED_IMPACT", 8_000)
    location_match_cutoff: float = _f("SK_MATCH_CUTOFF", 85)
    # revenue-based ranking (used when the revenue-drop model output is available)
    red_revenue_lkr: float = _f("SK_RED_REVENUE_LKR", 75_000)          # revenue at risk that makes a tower RED
    critical_bonus_lkr: float = _f("SK_CRITICAL_BONUS_LKR", 250_000)   # priority weight for hospitals etc.
    lkr_per_sub_hour: float = _f("SK_LKR_PER_SUB_HOUR", 0.6)           # fallback when no revenue forecast

    # ---- actions ----------------------------------------------------------
    generator_speed_kmh: float = _f("SK_GEN_SPEED", 35)
    road_factor: float = _f("SK_ROAD_FACTOR", 1.3)                      # straight-line -> road distance
    generator_mobilise_h: float = _f("SK_GEN_MOBILISE_H", 0.5)
    capacity_reduction_load_cut: float = _f("SK_CAP_REDUCTION", 0.25)   # 25 % lower load in power-save mode
    neighbour_radius_km: float = _f("SK_NEIGHBOUR_KM", 3.0)
    assume_refuel: bool = os.getenv("SK_ASSUME_REFUEL", "true").lower() == "true"   # refuel trip planned
    min_dispatch_lkr: float = _f("SK_MIN_DISPATCH_LKR", 2000)          # below this a generator stays in reserve
    refuel_margin_h: float = _f("SK_REFUEL_MARGIN_H", 1.0)              # refuel this long before the tank is empty
    forecast_max_age_h: float = _f("SK_FORECAST_MAX_AGE_H", 36)         # TS forecasts are overwritten daily
    plan_offair_h: float = _f("SK_PLAN_OFFAIR_H", 2)                     # fleet check: PLAN tier threshold
    battery_cost_lkr_per_ah: float = _f("SK_BATTERY_COST_LKR_PER_AH", 3500)  # 48 V bank, for payback (assumption)

    region_name: str = os.getenv("SK_REGION", "Colombo South pilot")

    extra: dict = field(default_factory=dict)


SETTINGS = Settings()
SETTINGS.output_dir.mkdir(parents=True, exist_ok=True)
