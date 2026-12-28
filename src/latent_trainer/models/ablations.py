"""
Ablation rows of the event model: one design change on the tuned baseline.

Each row copies the baseline's confirmed hyperparameters
(``output/hpo/<base>/best_config.json``), changes one design choice and is
trained by the existing final stage as its own experiment ``<base>_<row>``,
so every evaluation command reads it like the baseline.

* Encoder (5 seeds): A0 stats only, A2 time and matchup in the level-1 query,
  A3 several pooling queries, A4 self-attention within the tick, J
  cross-player attention (comparison only: its latent describes the pair).
* Secondary (3 seeds): D adversary also on ``mu``, T15 a 15% tail, Tc
  training games cut at the loser's measured collapse, T0 no tail cut.

``servable`` says whether a row may replace the served model: J may not,
because its latent mixes in the opponent, so own-latent traversal is no
longer the player's own change; T0 may not, because it trains on the game
ends the cut exists to keep out.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ABLATIONS: dict[str, dict] = {
    "A0": {
        "label": "stats only (no events)",
        "params": {"level1_mode": "stats_only"},
        "config": {},
        "seeds": 5,
        "servable": True,
    },
    "A2": {
        "label": "time and matchup in the level-1 query",
        "params": {"level1_mode": "query_context"},
        "config": {},
        "seeds": 5,
        "servable": True,
    },
    "A3": {
        "label": "several learned pooling queries",
        "params": {"level1_mode": "seeds"},
        "config": {},
        "seeds": 5,
        "servable": True,
    },
    "A4": {
        "label": "self-attention within the tick",
        "params": {"level1_mode": "contextual"},
        "config": {},
        "seeds": 5,
        "servable": True,
    },
    "J": {
        "label": "cross-player attention (comparison only)",
        "params": {"joint": True},
        "config": {},
        "seeds": 5,
        "servable": False,
    },
    "D": {
        "label": "adversary also on mu",
        "params": {"adversary_on_mu": True},
        "config": {},
        "seeds": 3,
        "servable": True,
    },
    "T15": {
        "label": "15% tail",
        "params": {},
        "config": {"drop_tail_frac": 0.15},
        "seeds": 3,
        "servable": True,
    },
    "Tc": {
        "label": "training games cut at the loser's collapse",
        "params": {},
        "config": {"tail_mode": "collapse"},
        "seeds": 3,
        "servable": True,
    },
    "T0": {
        "label": "no tail cut",
        "params": {},
        "config": {"drop_tail_frac": 0.0},
        "seeds": 3,
        "servable": False,
    },
}


def ablation_name(base: str, row: str) -> str:
    """
    Return the experiment name of an ablation row.

    Parameters
    ----------
    base : str
        Baseline experiment (e.g. ``event_v1``).
    row : str
        Row of :data:`ABLATIONS`.

    Returns
    -------
    str
        ``<base>_<row>``.
    """
    return f"{base}_{row}"


def prepare_ablation(base_dir: Path, row_dir: Path, row: str) -> dict:
    """
    Write the row's ``best_config.json``: the baseline's with one change.

    Parameters
    ----------
    base_dir : Path
        ``output/hpo/<base>`` (must hold ``best_config.json``).
    row_dir : Path
        ``output/hpo/<base>_<row>``.
    row : str
        Row of :data:`ABLATIONS`.

    Returns
    -------
    dict
        The written configuration.

    Raises
    ------
    FileNotFoundError
        If the baseline has no ``best_config.json``.
    ValueError
        If the row is unknown, or the row folder already holds a different
        configuration (a rerun must not silently change a row).
    """
    if row not in ABLATIONS:
        raise ValueError(f"unknown ablation {row!r}; choose from {sorted(ABLATIONS)}")
    base_path = base_dir / "best_config.json"
    if not base_path.exists():
        raise FileNotFoundError(f"{base_path} missing; confirm the baseline first")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    spec = ABLATIONS[row]
    params = {**base["params"], **spec["params"]}
    written = {
        "params": params,
        "cache_sha256": base.get("cache_sha256"),
        "ablation": {
            "row": row,
            "label": spec["label"],
            "base": base_dir.name,
            "params": spec["params"],
            "config": spec["config"],
        },
    }
    path = row_dir / "best_config.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        same = {k: existing.get(k) for k in written} == written
        if not same:
            raise ValueError(f"{path} holds a different configuration")
        return existing
    row_dir.mkdir(parents=True, exist_ok=True)
    written["created"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(written, indent=2), encoding="utf-8")
    return written
