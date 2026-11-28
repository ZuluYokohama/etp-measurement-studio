"""ETP-authentic RLM long-context benchmarks: S-NIAH, OOLONG, and OOLONG-Pairs."""

from __future__ import annotations

import random
from typing import Any

from etp_measurement.rlm.engine import RLMConfig, run_rlm_audit

_OOLONG_CATEGORIES = (
    "DEAD_CHANNEL",
    "MISSING_RTD",
    "STUCK_PRESSURE",
    "VARIANCE_BREACH",
    "RECONCILED",
)


def _generate_s_niah_case(rng: random.Random) -> tuple[str, str, int]:
    """Generate a >110 KB 1600-line SCADA CSV log with a single seeded dead-channel needle."""
    n_lines = 1600
    needle_idx = rng.randint(300, 1300)
    expected_asset = f"MTR-{rng.randint(800, 999)}"
    lines = ["scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note"]
    for idx in range(1, n_lines + 1):
        day = 1 + (idx // 60)
        minute = idx % 60
        ts = f"2026-11-{day:02d}T{(idx // 60) % 24:02d}:{minute:02d}:00Z"
        if idx == needle_idx:
            lines.append(
                f"{idx:05d},{expected_asset},{ts},-999.25,NULL,55.00,DEAD_CHANNEL_NEEDLE"
            )
        else:
            aid = f"MTR-{(idx % 10) + 101}"
            vol = round(500.0 + rng.uniform(-25.0, 25.0), 2)
            temp = round(72.0 + (idx % 7) * 0.4 + rng.uniform(-0.3, 0.3), 2)
            press = round(44.0 + (idx % 11) * 0.35 + rng.uniform(-0.2, 0.2), 2)
            lines.append(
                f"{idx:05d},{aid},{ts},{vol:.2f},{temp:.2f},{press:.2f},OK_STEADY_TELEMETRY_SCAN"
            )
    return "\n".join(lines) + "\n", expected_asset, needle_idx


def _generate_oolong_case(rng: random.Random) -> tuple[str, dict[str, int]]:
    """Generate a 120-record unlabeled FLOWCAL/SCADA ledger across 5 operational regimes."""
    n_records = 120
    regime_schedule = [_OOLONG_CATEGORIES[i % len(_OOLONG_CATEGORIES)] for i in range(n_records)]
    rng.shuffle(regime_schedule)

    expected_counts = {cat: 0 for cat in _OOLONG_CATEGORIES}
    lines = ["record_id,asset_id,ticket_bbl,scada_vol_bbl,temp_f,pressure_history"]
    for idx, regime in enumerate(regime_schedule, start=1):
        expected_counts[regime] += 1
        rec_id = f"TK-{idx:04d}"
        aid = f"AST-{(idx % 12) + 1:02d}"
        base_vol = round(rng.uniform(800.0, 2200.0), 2)
        p_base = round(rng.uniform(35.0, 65.0), 2)
        p_hist = ";".join(f"{p_base + k * 0.15:.2f}" for k in range(4))
        temp_val = f"{round(rng.uniform(62.0, 92.0), 2):.2f}"
        ticket_vol = base_vol
        scada_vol = round(base_vol * (1.0 + rng.uniform(-0.001, 0.001)), 2)

        if regime == "DEAD_CHANNEL":
            scada_vol = -999.25
        elif regime == "MISSING_RTD":
            temp_val = "NULL" if idx % 2 == 0 else "NA"
        elif regime == "STUCK_PRESSURE":
            stuck_p = round(rng.uniform(38.0, 58.0), 2)
            p_hist = ";".join([f"{stuck_p:.2f}"] * 4)
        elif regime == "VARIANCE_BREACH":
            sign = 1.0 if idx % 2 == 0 else -1.0
            scada_vol = round(base_vol * (1.0 + sign * rng.uniform(0.012, 0.035)), 2)

        scada_str = f"{scada_vol:.2f}"
        lines.append(f"{rec_id},{aid},{ticket_vol:.2f},{scada_str},{temp_val},{p_hist}")

    return "\n".join(lines) + "\n", expected_counts


def _generate_oolong_pairs_case(rng: random.Random) -> tuple[str, list[tuple[str, str]]]:
    """Generate 24 assets x 80 period entries for O(N^2) pairwise discrepancy+missing-RTD matching."""
    n_assets = 24
    n_periods = 80
    assets = [f"AST-{i:02d}" for i in range(1, n_assets + 1)]
    shuffled = list(assets)
    rng.shuffle(shuffled)

    both_assets = set(shuffled[:7])
    breach_only_assets = set(shuffled[7:13])
    missing_only_assets = set(shuffled[13:19])

    breach_period: dict[str, int] = {}
    missing_period: dict[str, int] = {}
    for aid in assets:
        p1 = rng.randint(5, n_periods - 2)
        p2 = (p1 + rng.randint(3, 17)) % n_periods
        if aid in both_assets:
            breach_period[aid] = p1
            missing_period[aid] = p2
        elif aid in breach_only_assets:
            breach_period[aid] = p1
        elif aid in missing_only_assets:
            missing_period[aid] = p2

    lines = ["Date | Asset | Role | Ticket_BBL | SCADA_BBL | Temp_F"]
    for aid in assets:
        role = "delivery" if int(aid.split("-")[1]) % 2 == 0 else "receipt"
        for p in range(n_periods):
            day = 1 + (p % 28)
            month = 10 + (p // 28)
            date_str = f"2026-{month:02d}-{day:02d}"
            ticket = round(rng.uniform(900.0, 1600.0), 2)
            scada = round(ticket * (1.0 + rng.uniform(-0.0008, 0.0008)), 2)
            temp_str = f"{round(rng.uniform(64.0, 88.0), 2):.2f}"
            if breach_period.get(aid) == p:
                scada = round(ticket * 1.025, 2)
            if missing_period.get(aid) == p:
                temp_str = "NULL" if p % 2 == 0 else "NA"
            lines.append(f"{date_str} | {aid} | {role} | {ticket:.2f} | {scada:.2f} | {temp_str}")

    qualifying = sorted(both_assets)
    expected_pairs = [
        (qualifying[i], qualifying[j])
        for i in range(len(qualifying))
        for j in range(i + 1, len(qualifying))
    ]
    return "\n".join(lines) + "\n", expected_pairs


def run_rlm_benchmarks(seed: int = 42) -> dict[str, Any]:
    """Run deterministic S-NIAH, OOLONG, and OOLONG-Pairs benchmarks with seeded `random.Random`."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)

    # 1. S-NIAH (O(1) constant needle in >110 KB haystack)
    s_niah_log, expected_asset, needle_row = _generate_s_niah_case(rng)
    s_niah_res = run_rlm_audit(
        s_niah_log,
        "Locate the dead channel asset with -999.25 and DEAD_CHANNEL_NEEDLE.",
        config=RLMConfig(max_iterations=8, max_subcalls=16),
    )
    s_niah_combined = f"{s_niah_res['answer']} {s_niah_res['final_var_value']}"
    s_niah_passed = bool(s_niah_res["verified"]) and expected_asset in s_niah_combined

    # 2. OOLONG (O(N) linear map-reduce classification)
    oolong_ledger, expected_counts = _generate_oolong_case(rng)
    oolong_res = run_rlm_audit(
        oolong_ledger,
        "Classify all 120 OOLONG FLOWCAL/SCADA ledger records into category counts using batched map-reduce.",
        config=RLMConfig(max_iterations=8, max_subcalls=16),
    )
    fv_oolong = oolong_res["final_var_value"] if isinstance(oolong_res["final_var_value"], dict) else {}
    observed_counts = fv_oolong.get("counts", {}) if isinstance(fv_oolong.get("counts"), dict) else {}
    oolong_score = sum(
        0.75 ** abs(int(observed_counts.get(cat, 0)) - expected_counts[cat])
        for cat in _OOLONG_CATEGORIES
    ) / len(_OOLONG_CATEGORIES)
    oolong_passed = bool(oolong_res["verified"]) and observed_counts == expected_counts

    # 3. OOLONG-Pairs (O(N^2) pairwise cross-asset aggregation)
    pairs_text, expected_pairs = _generate_oolong_pairs_case(rng)
    pairs_res = run_rlm_audit(
        pairs_text,
        (
            "Evaluate OOLONG_PAIRS across all asset period entries and return all unique sorted pairs "
            "(asset_1, asset_2) where both assets have both discrepancy_breach and missing_rtd."
        ),
        config=RLMConfig(max_iterations=8, max_subcalls=32),
    )
    fv_pairs = pairs_res["final_var_value"] if isinstance(pairs_res["final_var_value"], dict) else {}
    raw_pairs = fv_pairs.get("pairs", []) if isinstance(fv_pairs.get("pairs"), list) else []
    observed_pairs_set = {
        tuple(sorted((str(p[0]), str(p[1]))))
        for p in raw_pairs
        if isinstance(p, (list, tuple)) and len(p) == 2
    }
    expected_pairs_set = set(expected_pairs)
    tp = len(observed_pairs_set & expected_pairs_set)
    precision = tp / len(observed_pairs_set) if observed_pairs_set else 0.0
    recall = tp / len(expected_pairs_set) if expected_pairs_set else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    pairs_passed = bool(pairs_res["verified"]) and f1 == 1.0 and len(expected_pairs_set) > 0

    all_passed = s_niah_passed and oolong_passed and pairs_passed
    return {
        "seed": seed,
        "s_niah": {
            "passed": s_niah_passed,
            "complexity": "O(1)",
            "context_bytes": len(s_niah_log.encode("utf-8")),
            "needle_row": needle_row,
            "expected_asset": expected_asset,
            "iterations": s_niah_res["iterations"],
            "subcall_count": s_niah_res["subcall_count"],
        },
        "oolong": {
            "passed": oolong_passed,
            "complexity": "O(N)",
            "expected_counts": expected_counts,
            "observed_counts": observed_counts,
            "score": round(oolong_score, 6),
            "iterations": oolong_res["iterations"],
            "subcall_count": oolong_res["subcall_count"],
        },
        "oolong_pairs": {
            "passed": pairs_passed,
            "complexity": "O(N^2)",
            "expected_pair_count": len(expected_pairs_set),
            "observed_pair_count": len(observed_pairs_set),
            "f1": round(f1, 6),
            "iterations": pairs_res["iterations"],
            "subcall_count": pairs_res["subcall_count"],
        },
        "all_passed": all_passed,
    }


__all__ = ["run_rlm_benchmarks"]
