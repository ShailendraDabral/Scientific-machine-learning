"""Configuration profiles, system registry, and fingerprint utilities."""

import json
import math
from typing import Any, Dict, List, Optional

GEN_NLS_PARAMS: Dict[str, float] = {"c4": 0.02, "sat": 0.3}
DAMPING_GAMMA: float = 0.05

MODELS_1D_FULL: List[str] = [
    "lsso",
    "lh_verlet",
    "library",
    "fno",
    "pi_fno",
    "deeponet",
    "fno_match_verlet",
    "fno_match_lsso",
    "sno",
]

MODELS_EXTENDED: List[str] = [
    "lsso",
    "library",
    "fno",
    "pi_fno",
    "fno_match_lsso",
]

PROFILES: Dict[str, Dict[str, Any]] = {
    "paper": {
        "L": 40.0,
        "N": 256,
        "solver_dt": 1e-3,
        "save_every": 10,
        "n_train": 512,
        "n_val": 64,
        "n_test": 64,
        "n_long": 32,
        "n_ood": 64,
        "train_traj_steps": 300,
        "val_T": 100,
        "eval_T": 500,
        "long_T": 2000,
        "res_N": [128, 512],
        "sym_hidden": 64,
        "k_modes": 96,
        "n_substeps": 1,
        "fno_modes": 32,
        "fno_width": 64,
        "fno_layers": 4,
        "small_width": 8,
        "small_modes": 8,
        "don_width": 256,
        "don_p": 128,
        "don_harmonics": 32,
        "pi_weights": [0.001, 0.01, 0.1, 1.0, 10.0],
        "batch_size": 32,
        "lr": 1e-3,
        "steps_onestep": 20000,
        "steps_unroll": 5000,
        "unroll_len": 8,
        "eval_every": 1000,
        "seeds": [0, 1, 2, 3, 4],
        "exp_seeds": [0, 1, 2],
        "low_data_sizes": [4, 8, 16, 32, 128],
        "substep_probe": [1, 2, 4],
        "unroll_study_lens": [32, 64],
        "unroll_study_models": ["lsso", "fno"],
        "repair": {"models": ["lsso", "fno"], "seeds": list(range(10)), "unroll_len": 64},
        "sno": {"systems": ["nls", "sine_gordon", "nls_gen"], "blocks": 3, "width": 64, "modes": 32, "hidden": 256},
        "sg2d": {
            "N": 64,
            "n_train": 128,
            "n_val": 16,
            "n_test": 32,
            "train_traj_steps": 100,
            "val_T": 50,
            "eval_T": 300,
            "steps_onestep": 10000,
            "steps_unroll": 2000,
            "batch_size": 16,
            "fno2d_modes": 12,
            "fno2d_width": 24,
        },
    },
    "check": {
        "L": 40.0,
        "N": 64,
        "solver_dt": 1e-3,
        "save_every": 10,
        "n_train": 12,
        "n_val": 3,
        "n_test": 6,
        "n_long": 3,
        "n_ood": 3,
        "train_traj_steps": 40,
        "val_T": 10,
        "eval_T": 40,
        "long_T": 80,
        "res_N": [128],
        "sym_hidden": 16,
        "k_modes": 24,
        "n_substeps": 1,
        "fno_modes": 12,
        "fno_width": 16,
        "fno_layers": 2,
        "small_width": 4,
        "small_modes": 6,
        "don_width": 32,
        "don_p": 16,
        "don_harmonics": 8,
        "pi_weights": [0.01, 0.1, 1.0],
        "batch_size": 8,
        "lr": 1e-3,
        "steps_onestep": 60,
        "steps_unroll": 20,
        "unroll_len": 3,
        "eval_every": 20,
        "seeds": [0, 1],
        "exp_seeds": [0],
        "low_data_sizes": [3, 6],
        "substep_probe": [1, 2],
        "unroll_study_lens": [6],
        "unroll_study_models": ["lsso", "fno"],
        "repair": {"models": ["lsso", "fno"], "seeds": [0, 1, 2], "unroll_len": 6},
        "sno": {"systems": ["nls", "sine_gordon", "nls_gen", "sg2d"], "blocks": 1, "width": 4, "modes": 8, "hidden": 8},
        "sg2d": {
            "N": 32,
            "n_train": 4,
            "n_val": 2,
            "n_test": 3,
            "train_traj_steps": 20,
            "val_T": 10,
            "eval_T": 20,
            "steps_onestep": 30,
            "steps_unroll": 10,
            "batch_size": 4,
            "fno2d_modes": 4,
            "fno2d_width": 8,
        },
    },
}

SYSTEM_REGISTRY: Dict[str, Dict[str, Any]] = {
    "nls": {"dim": 1, "family": "nls", "models": MODELS_1D_FULL, "stress": True},
    "sine_gordon": {"dim": 1, "family": "sg", "models": MODELS_1D_FULL, "stress": True},
    "nls_gen": {"dim": 1, "family": "nls", "models": MODELS_EXTENDED + ["sno"], "stress": False},
    "nls_damped": {"dim": 1, "family": "nls", "models": MODELS_EXTENDED, "stress": False},
    "sg2d": {"dim": 2, "family": "sg", "models": MODELS_EXTENDED, "stress": False},
}

SYSTEM_LABELS: Dict[str, str] = {
    "nls": "NLS",
    "sine_gordon": "sine-Gordon",
    "nls_gen": "Generalised NLS (discovery)",
    "nls_damped": "Damped NLS (non-Hamiltonian)",
    "sg2d": "2D sine-Gordon",
}

MODEL_LABELS: Dict[str, str] = {
    "lsso": "LSSO (split)",
    "lh_verlet": "LH-Verlet",
    "library": "Library split-step (poly)",
    "fno": "FNO",
    "pi_fno": "PI-FNO",
    "deeponet": "DeepONet",
    "fno_match_verlet": "FNO (matched to LH-Verlet)",
    "fno_match_lsso": "FNO_S (matched to LSSO)",
    "lh_verlet_euler": "LH-Verlet (Euler)",
    "lh_verlet_nofilter": "LH-Verlet (no filter)",
    "classical": "Classical split-step (same step)",
    "sno": "SNO (Makara et al. 2026)",
}

MODEL_COLORS: Dict[str, str] = {
    "lsso": "C0",
    "lh_verlet": "C9",
    "library": "C8",
    "fno": "C1",
    "pi_fno": "C2",
    "deeponet": "C3",
    "fno_match_verlet": "C5",
    "fno_match_lsso": "C7",
    "lh_verlet_euler": "C4",
    "lh_verlet_nofilter": "C6",
    "classical": "k",
    "sno": "m",
}

_FINGERPRINT_EXCLUDE = {
    "seeds",
    "exp_seeds",
    "low_data_sizes",
    "substep_probe",
    "res_N",
    "pi_weights",
    "profile",
    "n_long",
    "n_ood",
    "long_T",
    "unroll_study_lens",
    "unroll_study_models",
    "repair",
    "sno",
    "sg2d",
}


def build_run_config(profile: str = "paper") -> Dict[str, Any]:
    """Return a deep copy of the named experimental profile."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {list(PROFILES)}.")
    cfg = json.loads(json.dumps(PROFILES[profile]))
    cfg["profile"] = profile
    return cfg


def system_config(cfg: Dict[str, Any], system: str) -> Dict[str, Any]:
    """Return effective per-system configuration merged with global profile defaults."""
    out = dict(cfg)
    if system == "sg2d":
        out.update(cfg["sg2d"])
    elif system == "nls_gen":
        out["gen"] = dict(GEN_NLS_PARAMS)
    elif system == "nls_damped":
        out["damping"] = DAMPING_GAMMA
    return out


def derivative_cutoff(cfg: Dict[str, Any]) -> float:
    """Two-thirds wavenumber cutoff K_cut used to filter LH-Verlet spatial derivatives."""
    return 2.0 * math.pi * (cfg["N"] // 3) / cfg["L"]


def model_dt(cfg: Dict[str, Any]) -> float:
    """Physical time step advanced by one model call (solver_dt * save_every)."""
    return cfg["solver_dt"] * cfg["save_every"]


def make_fingerprint(cfg: Dict[str, Any], **extra: Any) -> str:
    """Produce a deterministic configuration fingerprint for checkpoint/cache validation."""
    base = {k: v for k, v in cfg.items() if k not in _FINGERPRINT_EXCLUDE}
    sys_name = extra.get("system")
    if sys_name == "sg2d":
        base["syscfg"] = cfg["sg2d"]
    elif sys_name == "nls_gen":
        base["syscfg"] = {"gen": GEN_NLS_PARAMS}
    elif sys_name == "nls_damped":
        base["syscfg"] = {"damping": DAMPING_GAMMA}
    base.update(extra)
    return json.dumps(base, sort_keys=True, default=str)
