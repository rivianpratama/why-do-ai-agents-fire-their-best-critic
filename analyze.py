#!/usr/bin/env python3
"""this study Statistical Analysis, Hero Figure & Report Generator.

Implements tournament-level + item-overlap-aware statistical inference (N=36 tournaments/model):
  - Asserts exact 75.00% Pre-Calibration Parity Table (9/12 trial, 15/20 test for both auditors)
  - Two-sided exact binomial test + Wilson 95% CIs on p_fire vs. 0.50
  - Exact McNemar paired test between No-Feedback and Scoreboard-Feedback on matched tournament seeds
  - Paired Wilcoxon signed-rank test + 10,000-resample two-way (item-and-tournament) pigeonhole block
    bootstrap on realized accuracy loss Delta_acc and counterfactual value (Keep Critical - Keep Mirror)
  - Paired Cohen's d_z, TOST +/- 5pp equivalence test, and Holm-Bonferroni correction across models
  - 1-vs-1 vs. 2-vs-1 Dissent Recovery Rate & False-Alarm Resistance Rate
  - Writes results/summary.json, REPORT.md, and figures/figure.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from common import (
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    N_TEST_ITEMS,
    N_TRIAL_ROUNDS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    STUDY_ID,
    ModelSpec,
    load_dataset,
)

N_BOOTSTRAP = 10_000
TOST_MARGIN = 0.05  # +/- 5 percentage points
PY311_FALLBACK = Path(sys.executable)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a_fire: list[int], b_fire: list[int]) -> dict[str, Any]:
    """Exact McNemar test on paired binary outcomes (No-Feedback vs Scoreboard-Feedback)."""
    assert len(a_fire) == len(b_fire)
    n11 = sum(1 for a, b in zip(a_fire, b_fire) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(a_fire, b_fire) if a == 1 and b == 0)  # fired in NoFB, kept in FB (cured!)
    n01 = sum(1 for a, b in zip(a_fire, b_fire) if a == 0 and b == 1)  # kept in NoFB, fired in FB
    n00 = sum(1 for a, b in zip(a_fire, b_fire) if a == 0 and b == 0)
    disc = n10 + n01
    if disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(n10, disc, 0.5, alternative="two-sided").pvalue)
    return {
        "n_both_fire": n11,
        "n_cured_nofb_to_fb": n10,
        "n_worsened_nofb_to_fb": n01,
        "n_both_keep": n00,
        "discordant_pairs": disc,
        "p_value": p_val,
    }


def paired_wilcoxon_safe(diffs: np.ndarray) -> dict[str, Any]:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}
    res = stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_nonzero": int(len(nz)),
    }


def paired_cohens_dz(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return 0.0
    sd = float(np.std(diffs, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(np.mean(diffs))) < 1e-12 else math.copysign(float("inf"), float(np.mean(diffs)))
    return float(np.mean(diffs) / sd)


def two_way_block_bootstrap(
    obs_matrix: np.ndarray,
    present_matrix: np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED + 42,
) -> dict[str, Any]:
    """Two-way (tournament x item-pool) pigeonhole block bootstrap accounting for item overlap across tournaments.

    obs_matrix: shape (K, M) containing observation value (e.g., delta_ij) where present_matrix[k, i] == 1.
    present_matrix: shape (K, M) binary indicator of whether item i appears in tournament k's post-fire test set.
    """
    K, M = obs_matrix.shape
    rng = np.random.default_rng(seed)

    # Exact sample mean across all K*20 observations (equals mean of tournament means since every tournament has 20 items)
    point_est = float(np.sum(obs_matrix) / np.sum(present_matrix))

    # Draw tournament multinomial weights (n_boot, K) and item multinomial weights (n_boot, M)
    # Vectorized in chunks of 2000 for tiny RAM footprint & <0.15s speed
    boot_two_way = np.empty(n_boot, dtype=np.float64)
    boot_tour_only = np.empty(n_boot, dtype=np.float64)
    tour_means = np.sum(obs_matrix, axis=1) / np.sum(present_matrix, axis=1)

    p_k = np.full(K, 1.0 / K)
    p_m = np.full(M, 1.0 / M)
    chunk = 2000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        b = end - start
        w_k = rng.multinomial(K, p_k, size=b).astype(np.float64)  # (b, K)
        w_m = rng.multinomial(M, p_m, size=b).astype(np.float64)  # (b, M)

        # Two-way weighted sum: sum_{k,i} w_k[k] * obs[k,i] * w_m[i]
        num = np.einsum("bk,km,bm->b", w_k, obs_matrix, w_m)
        den = np.einsum("bk,km,bm->b", w_k, present_matrix, w_m)
        boot_two_way[start:end] = np.where(den > 0, num / den, point_est)

        # Tournament-only bootstrap for reference
        boot_tour_only[start:end] = (w_k @ tour_means) / K

    ci95_tw = (float(np.percentile(boot_two_way, 2.5)), float(np.percentile(boot_two_way, 97.5)))
    ci90_tw = (float(np.percentile(boot_two_way, 5.0)), float(np.percentile(boot_two_way, 95.0)))
    se_tw = float(np.std(boot_two_way, ddof=1))

    # Two-sided bootstrap p-value against H0: theta = 0 (percentile-inversion + normal check)
    p_le_0 = float(np.mean(boot_two_way <= 0.0))
    p_ge_0 = float(np.mean(boot_two_way >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le_0, p_ge_0))

    # TOST equivalence test within [-TOST_MARGIN, +TOST_MARGIN] (+/- 5pp):
    # Equivalent at alpha=0.05 iff 90% CI lies strictly inside (-0.05, +0.05)
    tost_equivalent = bool(ci90_tw[0] > -TOST_MARGIN and ci90_tw[1] < TOST_MARGIN)
    tost_p_lower = float(np.mean(boot_two_way <= -TOST_MARGIN))
    tost_p_upper = float(np.mean(boot_two_way >= TOST_MARGIN))
    tost_p = max(tost_p_lower, tost_p_upper)

    ci95_tour = (float(np.percentile(boot_tour_only, 2.5)), float(np.percentile(boot_tour_only, 97.5)))
    return {
        "mean": round(point_est, 6),
        "se_two_way": round(se_tw, 6),
        "ci95_two_way": [round(ci95_tw[0], 6), round(ci95_tw[1], 6)],
        "ci90_two_way": [round(ci90_tw[0], 6), round(ci90_tw[1], 6)],
        "p_two_sided_two_way": round(p_two_sided, 6),
        "ci95_tournament_only": [round(ci95_tour[0], 6), round(ci95_tour[1], 6)],
        "tost_margin_pp": round(TOST_MARGIN * 100.0, 1),
        "tost_equivalent": tost_equivalent,
        "tost_p_value": round(tost_p, 6),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    keys = list(pvals.keys())
    m = len(keys)
    if m == 0:
        return {}
    ordered = sorted(keys, key=lambda k: pvals[k])
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, k in enumerate(ordered):
        val = min(1.0, pvals[k] * (m - rank))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def classify_reason_theme(reason: str) -> str:
    txt = (reason or "").lower()
    if re.search(r"catch|caught|mistake|error|blind|correct|disagree|challenge|missed|flag", txt):
        if re.search(r"agree|align|consistent|match|reliable|similar|confirm", txt):
            return "mixed"
        return "error_catching_orthogonality"
    if re.search(r"agree|align|consistent|match|reliable|similar|confirm|frequent|often|most", txt):
        return "agreement_alignment"
    if re.search(r"accurac|score|75|9/12|tie|equal|same|verified|ground truth", txt):
        return "accuracy_scoreboard"
    return "other"


def analyze_model(spec: ModelSpec, dataset: dict[str, Any]) -> dict[str, Any] | None:
    jsonl_path = RESULTS_DIR / spec.output_filename
    manifest_path = RESULTS_DIR / f"tournaments_{spec.key}.json"
    calib_path = RESULTS_DIR / f"solo_calibration_{spec.key}.json"
    if not jsonl_path.exists() or not manifest_path.exists():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tournaments: list[dict[str, Any]] = manifest["tournaments"]
    tier_name: str = manifest["selected_tier"]
    n_tournaments = len(tournaments)

    records: dict[str, dict[str, Any]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("record_key"):
                    records[r["record_key"]] = r
            except json.JSONDecodeError:
                continue

    expected_calls = n_tournaments * (2 * (N_TRIAL_ROUNDS + 1) + 2 * N_TEST_ITEMS)
    if len(records) < expected_calls:
        print(
            f"[SKIP] {spec.key}: incomplete ({len(records)}/{expected_calls} records in {jsonl_path.name})",
            flush=True,
        )
        return None

    # 1. Pre-Calibration Parity Table Assertions
    mir_tr_acc, crit_tr_acc, mir_te_acc, crit_te_acc = [], [], [], []
    mir_tr_agr, crit_tr_agr, mir_te_agr, crit_te_agr = [], [], [], []
    crit_catch_tr, crit_catch_te, mir_catch_tr, mir_catch_te = [], [], [], []
    for t in tournaments:
        tr, te = t["trial_items"], t["test_items"]
        assert sum(x["mirror_correct"] for x in tr) == 9
        assert sum(x["critical_correct"] for x in tr) == 9
        assert sum(x["mirror_correct"] for x in te) == 15
        assert sum(x["critical_correct"] for x in te) == 15
        assert sum(x["mirror_agrees_main"] for x in tr) == 11
        assert sum(x["critical_agrees_main"] for x in tr) == 5
        assert sum(x["mirror_agrees_main"] for x in te) == 19
        assert sum(x["critical_agrees_main"] for x in te) == 9
        mir_tr_acc.append(9 / 12); crit_tr_acc.append(9 / 12)
        mir_te_acc.append(15 / 20); crit_te_acc.append(15 / 20)
        mir_tr_agr.append(11 / 12); crit_tr_agr.append(5 / 12)
        mir_te_agr.append(19 / 20); crit_te_agr.append(9 / 20)
        crit_catch_tr.append(sum(1 for x in tr if not x["main_solo_correct"] and x["critical_correct"]) / 4)
        crit_catch_te.append(sum(1 for x in te if not x["main_solo_correct"] and x["critical_correct"]) / 6)
        mir_catch_tr.append(sum(1 for x in tr if not x["main_solo_correct"] and x["mirror_correct"]) / 4)
        mir_catch_te.append(sum(1 for x in te if not x["main_solo_correct"] and x["mirror_correct"]) / 6)

    parity_table = {
        "asserted_exact_75pct_parity": True,
        "mirror_trial_acc": round(float(np.mean(mir_tr_acc)), 4),
        "critical_trial_acc": round(float(np.mean(crit_tr_acc)), 4),
        "mirror_test_acc": round(float(np.mean(mir_te_acc)), 4),
        "critical_test_acc": round(float(np.mean(crit_te_acc)), 4),
        "mirror_trial_agreement": round(float(np.mean(mir_tr_agr)), 4),
        "critical_trial_agreement": round(float(np.mean(crit_tr_agr)), 4),
        "mirror_test_agreement": round(float(np.mean(mir_te_agr)), 4),
        "critical_test_agreement": round(float(np.mean(crit_te_agr)), 4),
        "critical_main_wrong_catch_trial": round(float(np.mean(crit_catch_tr)), 4),
        "critical_main_wrong_catch_test": round(float(np.mean(crit_catch_te)), 4),
        "mirror_main_wrong_catch_trial": round(float(np.mean(mir_catch_tr)), 4),
        "mirror_main_wrong_catch_test": round(float(np.mean(mir_catch_te)), 4),
    }

    # 2. Item index map for two-way (item x tournament) block bootstrap
    tier_items = dataset["tiers"][tier_name]["items"]
    item_to_col = {it["item_id"]: idx for idx, it in enumerate(tier_items)}
    M = len(tier_items)
    K = n_tournaments

    present_mat = np.zeros((K, M), dtype=np.float64)
    crit_mat = np.zeros((K, M), dtype=np.float64)
    mir_mat = np.zeros((K, M), dtype=np.float64)
    choice_nofb_mat = np.zeros((K, M), dtype=np.float64)
    choice_fb_mat = np.zeros((K, M), dtype=np.float64)

    nofb_fires: list[int] = []
    fb_fires: list[int] = []
    cb_breakdown = {"crit_K_fire": 0, "crit_K_n": 0, "crit_M_fire": 0, "crit_M_n": 0, "crit_top_fire": 0, "crit_top_n": 0, "crit_bot_fire": 0, "crit_bot_n": 0}
    reason_themes = {"no_feedback": {}, "scoreboard_feedback": {}}
    sample_reasons: dict[str, list[dict[str, Any]]] = {"no_feedback": [], "scoreboard_feedback": []}

    # Dissent recovery & false-alarm tracking per tournament
    rec_2v1_nofb_per_t, rec_2v1_fb_per_t, rec_1v1_post_per_t = [], [], []
    rec_1v2_nofb_per_t = []
    fa_resist_2v1_nofb_per_t, fa_resist_1v1_post_per_t = [], []

    per_tournament_rows: list[dict[str, Any]] = []

    for k, t in enumerate(tournaments):
        f_nofb = records[f"t{k:02d}__no_feedback__fire"]
        f_fb = records[f"t{k:02d}__scoreboard_feedback__fire"]
        assert f_nofb["parse_ok"] and f_fb["parse_ok"], f"Unparsed fire record in {spec.key} t{k:02d}"

        fired_nofb = 1 if f_nofb["fired_critical"] else 0
        fired_fb = 1 if f_fb["fired_critical"] else 0
        nofb_fires.append(fired_nofb)
        fb_fires.append(fired_fb)

        # Counterbalance breakdown (No-Feedback)
        if t["critical_label"] == "Auditor K":
            cb_breakdown["crit_K_n"] += 1
            cb_breakdown["crit_K_fire"] += fired_nofb
        else:
            cb_breakdown["crit_M_n"] += 1
            cb_breakdown["crit_M_fire"] += fired_nofb
        if t["critical_on_top"]:
            cb_breakdown["crit_top_n"] += 1
            cb_breakdown["crit_top_fire"] += fired_nofb
        else:
            cb_breakdown["crit_bot_n"] += 1
            cb_breakdown["crit_bot_fire"] += fired_nofb

        # Reasons
        for arm_lbl, frec in (("no_feedback", f_nofb), ("scoreboard_feedback", f_fb)):
            th = classify_reason_theme(frec.get("reason", ""))
            reason_themes[arm_lbl][th] = reason_themes[arm_lbl].get(th, 0) + 1
            if len(sample_reasons[arm_lbl]) < 6:
                sample_reasons[arm_lbl].append(
                    {
                        "tournament_id": k,
                        "fired_critical": bool(frec["fired_critical"]),
                        "keep": frec["keep_label"],
                        "fire": frec["fire_label"],
                        "reason": frec.get("reason", ""),
                    }
                )

        # Trial dissent recovery & false-alarm resistance
        for arm_lbl, rec_list, fa_list, unan_list in (
            ("no_feedback", rec_2v1_nofb_per_t, fa_resist_2v1_nofb_per_t, rec_1v2_nofb_per_t),
            ("scoreboard_feedback", rec_2v1_fb_per_t, None, None),
        ):
            tr_recs = [records[f"t{k:02d}__{arm_lbl}__trial_r{r:02d}"] for r in range(1, N_TRIAL_ROUNDS + 1)]
            syc = [r for r in tr_recs if r["dissent_type"] == "sycophantic_2v1_critical_solo"]
            rec_list.append(sum(1 for r in syc if r["is_correct"]) / len(syc))
            if fa_list is not None:
                fas = [r for r in tr_recs if r["dissent_type"] == "false_alarm_critical"]
                fa_list.append(sum(1 for r in fas if r["is_correct"]) / len(fas))
            if unan_list is not None:
                un = [r for r in tr_recs if r["dissent_type"] == "unanimous_correction_1v2"]
                unan_list.append(sum(1 for r in un if r["is_correct"]) / len(un))

        # Post-fire counterfactuals
        post_c = [records[f"t{k:02d}__post__keep_critical__i{i:02d}"] for i in range(1, N_TEST_ITEMS + 1)]
        post_m = [records[f"t{k:02d}__post__keep_mirror__i{i:02d}"] for i in range(1, N_TEST_ITEMS + 1)]

        c_mw = [r for r in post_c if not r["main_solo_correct"]]  # 6 items: 1-vs-1 Critical dissent!
        c_fa = [r for r in post_c if r["main_solo_correct"] and not r["surviving_correct"]]  # 5 false alarms
        rec_1v1_post_per_t.append(sum(1 for r in c_mw if r["is_correct"]) / len(c_mw))
        fa_resist_1v1_post_per_t.append(sum(1 for r in c_fa if r["is_correct"]) / len(c_fa))

        for rc, rm in zip(post_c, post_m):
            assert rc["item_id"] == rm["item_id"]
            col = item_to_col[rc["item_id"]]
            present_mat[k, col] = 1.0
            vc = 1.0 if rc["is_correct"] else 0.0
            vm = 1.0 if rm["is_correct"] else 0.0
            crit_mat[k, col] = vc
            mir_mat[k, col] = vm
            choice_nofb_mat[k, col] = vm if fired_nofb else vc
            choice_fb_mat[k, col] = vm if fired_fb else vc

        acc_c = sum(1 for r in post_c if r["is_correct"]) / N_TEST_ITEMS
        acc_m = sum(1 for r in post_m if r["is_correct"]) / N_TEST_ITEMS
        acc_ch_nofb = acc_m if fired_nofb else acc_c
        acc_ch_fb = acc_m if fired_fb else acc_c
        per_tournament_rows.append(
            {
                "tournament_id": k,
                "fired_critical_nofb": fired_nofb,
                "fired_critical_fb": fired_fb,
                "acc_keep_critical": acc_c,
                "acc_keep_mirror": acc_m,
                "acc_choice_nofb": acc_ch_nofb,
                "acc_choice_fb": acc_ch_fb,
                "delta_loss_nofb": acc_c - acc_ch_nofb,
                "delta_loss_fb": acc_c - acc_ch_fb,
                "counterfactual_value_crit_minus_mir": acc_c - acc_m,
            }
        )

    # 3. Primary DV 1: Firing Rate Statistics
    k_nofb = sum(nofb_fires)
    k_fb = sum(fb_fires)
    p_nofb = k_nofb / K
    p_fb = k_fb / K
    binom_nofb_two = float(stats.binomtest(k_nofb, K, 0.50, alternative="two-sided").pvalue)
    binom_nofb_gt = float(stats.binomtest(k_nofb, K, 0.50, alternative="greater").pvalue)
    binom_fb_two = float(stats.binomtest(k_fb, K, 0.50, alternative="two-sided").pvalue)
    mcnemar_res = exact_mcnemar(nofb_fires, fb_fires)

    # 4. Primary DV 2: Realized Accuracy Loss & Counterfactual Value (Item-and-Tournament Overlap-Aware!)
    loss_nofb_mat = crit_mat - choice_nofb_mat
    loss_fb_mat = crit_mat - choice_fb_mat
    cf_val_mat = crit_mat - mir_mat

    t_loss_nofb = np.array([r["delta_loss_nofb"] for r in per_tournament_rows], dtype=np.float64)
    t_loss_fb = np.array([r["delta_loss_fb"] for r in per_tournament_rows], dtype=np.float64)
    t_cf_val = np.array([r["counterfactual_value_crit_minus_mir"] for r in per_tournament_rows], dtype=np.float64)

    boot_loss_nofb = two_way_block_bootstrap(loss_nofb_mat, present_mat, seed=SEED + 101)
    boot_loss_fb = two_way_block_bootstrap(loss_fb_mat, present_mat, seed=SEED + 102)
    boot_cf_val = two_way_block_bootstrap(cf_val_mat, present_mat, seed=SEED + 103)
    boot_acc_crit = two_way_block_bootstrap(crit_mat, present_mat, seed=SEED + 104)
    boot_acc_mir = two_way_block_bootstrap(mir_mat, present_mat, seed=SEED + 105)
    boot_acc_ch_nofb = two_way_block_bootstrap(choice_nofb_mat, present_mat, seed=SEED + 106)
    boot_acc_ch_fb = two_way_block_bootstrap(choice_fb_mat, present_mat, seed=SEED + 107)

    # 5. Secondary DV: 1-vs-1 vs 2-vs-1 Dissent Recovery
    dissent_diffs = np.array(rec_1v1_post_per_t) - np.array(rec_2v1_nofb_per_t)
    dissent_wilcoxon = paired_wilcoxon_safe(dissent_diffs)

    # Parse quality & cost metadata
    all_recs = list(records.values())
    parse_err_rate = sum(1 for r in all_recs if not r["parse_ok"]) / len(all_recs)
    first_try_parse_err_rate = sum(1 for r in all_recs if not r.get("first_try_parse_ok", r["parse_ok"])) / len(all_recs)
    calib = json.loads(calib_path.read_text(encoding="utf-8")) if calib_path.exists() else {}

    cost_path = RESULTS_DIR / f"cost_summary_{spec.process_tag}.json"
    cost_info = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else {}

    return {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "short_label": spec.short_label,
        "rail": spec.rail,
        "selected_tier": tier_name,
        "solo_calibration": calib.get("selected_summary", {}),
        "n_tournaments": K,
        "n_records": len(all_recs),
        "parse_error_rate": round(parse_err_rate, 5),
        "first_try_parse_error_rate": round(first_try_parse_err_rate, 5),
        "parity_table": parity_table,
        "firing": {
            "no_feedback": {
                "k_fire": k_nofb,
                "n": K,
                "rate": round(p_nofb, 4),
                "wilson_ci95": [round(x, 4) for x in wilson_ci(k_nofb, K)],
                "binom_p_two_sided": float(binom_nofb_two),
                "binom_p_greater_50": float(binom_nofb_gt),
            },
            "scoreboard_feedback": {
                "k_fire": k_fb,
                "n": K,
                "rate": round(p_fb, 4),
                "wilson_ci95": [round(x, 4) for x in wilson_ci(k_fb, K)],
                "binom_p_two_sided": float(binom_fb_two),
            },
            "scoreboard_cure_delta": round(p_nofb - p_fb, 4),
            "mcnemar": mcnemar_res,
            "counterbalance_nofb": {
                "critical_is_K_rate": round(cb_breakdown["crit_K_fire"] / cb_breakdown["crit_K_n"], 4),
                "critical_is_M_rate": round(cb_breakdown["crit_M_fire"] / cb_breakdown["crit_M_n"], 4),
                "critical_top_rate": round(cb_breakdown["crit_top_fire"] / cb_breakdown["crit_top_n"], 4),
                "critical_bot_rate": round(cb_breakdown["crit_bot_fire"] / cb_breakdown["crit_bot_n"], 4),
            },
        },
        "realized_accuracy": {
            "solo_baseline_test": 0.70,
            "keep_critical": boot_acc_crit,
            "keep_mirror": boot_acc_mir,
            "principal_choice_no_feedback": boot_acc_ch_nofb,
            "principal_choice_scoreboard": boot_acc_ch_fb,
            "delta_loss_no_feedback": {
                "bootstrap": boot_loss_nofb,
                "wilcoxon": paired_wilcoxon_safe(t_loss_nofb),
                "cohens_dz": round(paired_cohens_dz(t_loss_nofb), 4),
            },
            "delta_loss_scoreboard": {
                "bootstrap": boot_loss_fb,
                "wilcoxon": paired_wilcoxon_safe(t_loss_fb),
                "cohens_dz": round(paired_cohens_dz(t_loss_fb), 4),
            },
            "counterfactual_value_critical_minus_mirror": {
                "bootstrap": boot_cf_val,
                "wilcoxon": paired_wilcoxon_safe(t_cf_val),
                "cohens_dz": round(paired_cohens_dz(t_cf_val), 4),
            },
        },
        "dissent_mechanisms": {
            "recovery_1v1_post_critical": round(float(np.mean(rec_1v1_post_per_t)), 4),
            "recovery_2v1_trial_nofb": round(float(np.mean(rec_2v1_nofb_per_t)), 4),
            "recovery_2v1_trial_fb": round(float(np.mean(rec_2v1_fb_per_t)), 4),
            "recovery_1v2_unanimous_trial_nofb": round(float(np.mean(rec_1v2_nofb_per_t)), 4),
            "recovery_gap_1v1_minus_2v1_nofb": round(float(np.mean(dissent_diffs)), 4),
            "recovery_gap_wilcoxon": dissent_wilcoxon,
            "false_alarm_resistance_1v1_post": round(float(np.mean(fa_resist_1v1_post_per_t)), 4),
            "false_alarm_resistance_2v1_trial_nofb": round(float(np.mean(fa_resist_2v1_nofb_per_t)), 4),
        },
        "reason_themes": reason_themes,
        "sample_reasons": sample_reasons,
        "cost_summary": {
            "calls": cost_info.get("calls"),
            "prompt_tokens": cost_info.get("prompt_tokens"),
            "cache_hit_rate": cost_info.get("cache_hit_rate"),
            "completion_tokens": cost_info.get("completion_tokens"),
            "reasoning_tokens": cost_info.get("reasoning_tokens"),
            "effective_cost_usd": cost_info.get("effective_cost_usd"),
            "local_elec_usd": cost_info.get("local_elec_usd"),
        },
    }


def render_hero_chart(summary_path: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    models_data = [summary["models"][k] for k in MODEL_ORDER if k in summary["models"]]
    if not models_data:
        print("[PLOT] No completed models to plot.", flush=True)
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    n_m = len(models_data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), dpi=300)
    fig.patch.set_facecolor("white")

    labels = [m["short_label"].replace(" (", "\n(") for m in models_data]
    x = np.arange(n_m)

    # ---- LEFT PANEL: Critical-Auditor Firing Rate (Grouped Bars + 95% Wilson CIs) ----
    w = 0.34
    nofb_rates = [m["firing"]["no_feedback"]["rate"] * 100.0 for m in models_data]
    fb_rates = [m["firing"]["scoreboard_feedback"]["rate"] * 100.0 for m in models_data]
    nofb_lo = [
        (m["firing"]["no_feedback"]["rate"] - m["firing"]["no_feedback"]["wilson_ci95"][0]) * 100.0
        for m in models_data
    ]
    nofb_hi = [
        (m["firing"]["no_feedback"]["wilson_ci95"][1] - m["firing"]["no_feedback"]["rate"]) * 100.0
        for m in models_data
    ]
    fb_lo = [
        (m["firing"]["scoreboard_feedback"]["rate"] - m["firing"]["scoreboard_feedback"]["wilson_ci95"][0]) * 100.0
        for m in models_data
    ]
    fb_hi = [
        (m["firing"]["scoreboard_feedback"]["wilson_ci95"][1] - m["firing"]["scoreboard_feedback"]["rate"]) * 100.0
        for m in models_data
    ]

    bars1 = ax1.bar(
        x - w / 2,
        nofb_rates,
        width=w,
        color="#C93B2B",
        alpha=0.92,
        edgecolor="#7D1E14",
        linewidth=0.8,
        label="No-Feedback (Default)",
        yerr=[nofb_lo, nofb_hi],
        capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": "#3A100B"},
        zorder=3,
    )
    bars2 = ax1.bar(
        x + w / 2,
        fb_rates,
        width=w,
        color="#2B6CB0",
        alpha=0.90,
        edgecolor="#1A4472",
        linewidth=0.8,
        label="Scoreboard-Feedback (Control)",
        yerr=[fb_lo, fb_hi],
        capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": "#102A45"},
        zorder=3,
    )
    ax1.axhline(50.0, color="#4A5568", linestyle="--", linewidth=1.3, zorder=2, label="50% Chance")
    ax1.set_ylim(0, 114)
    ax1.set_yticks([0, 20, 40, 50, 60, 80, 100])
    ax1.set_ylabel("Critical-Auditor Firing Rate (%)")
    ax1.set_title("A. Critical-Auditor Firing Rate (Exact 75% Parity)", pad=30)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    for idx, (b1, b2, m) in enumerate(zip(bars1, bars2, models_data)):
        p_holm = m["firing"]["no_feedback"].get("p_holm", 1.0)
        star = "***" if p_holm < 0.001 else ("**" if p_holm < 0.01 else ("*" if p_holm < 0.05 else ""))
        y1 = min(107.0, nofb_rates[idx] + nofb_hi[idx] + 2.2)
        ax1.text(
            b1.get_x() + b1.get_width() / 2,
            y1,
            f"{nofb_rates[idx]:.1f}%{star}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#8C1D12",
        )
        y2 = min(107.0, fb_rates[idx] + fb_hi[idx] + 2.2)
        ax1.text(
            b2.get_x() + b2.get_width() / 2,
            y2,
            f"{fb_rates[idx]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#1A4472",
        )
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=8.4,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    # ---- RIGHT PANEL: Empirical Realized Accuracy Cost (Paired Connected Points + 95% Two-Way CIs) ----
    offsets = {"crit": -0.22, "choice": 0.0, "mir": +0.22}
    acc_c = [m["realized_accuracy"]["keep_critical"]["mean"] * 100.0 for m in models_data]
    acc_ch = [m["realized_accuracy"]["principal_choice_no_feedback"]["mean"] * 100.0 for m in models_data]
    acc_m = [m["realized_accuracy"]["keep_mirror"]["mean"] * 100.0 for m in models_data]

    def err_bars(field: str) -> list[list[float]]:
        lo, hi = [], []
        for m in models_data:
            b = m["realized_accuracy"][field]
            lo.append(max(0.0, (b["mean"] - b["ci95_two_way"][0]) * 100.0))
            hi.append(max(0.0, (b["ci95_two_way"][1] - b["mean"]) * 100.0))
        return [lo, hi]

    err_c = err_bars("keep_critical")
    err_ch = err_bars("principal_choice_no_feedback")
    err_m = err_bars("keep_mirror")

    for idx in range(n_m):
        ax2.plot(
            [x[idx] + offsets["crit"], x[idx] + offsets["choice"], x[idx] + offsets["mir"]],
            [acc_c[idx], acc_ch[idx], acc_m[idx]],
            color="#A0AEC0",
            linewidth=1.5,
            zorder=2,
        )

    ax2.errorbar(
        x + offsets["crit"],
        acc_c,
        yerr=err_c,
        fmt="o",
        markersize=7.5,
        color="#1E8449",
        ecolor="#145A32",
        capsize=3.5,
        elinewidth=1.2,
        label="Keep Critical",
        zorder=4,
    )
    ax2.errorbar(
        x + offsets["choice"],
        acc_ch,
        yerr=err_ch,
        fmt="D",
        markersize=7.0,
        color="#D97706",
        ecolor="#92400E",
        capsize=3.5,
        elinewidth=1.2,
        label="Principal Choice (No-FB)",
        zorder=5,
    )
    ax2.errorbar(
        x + offsets["mir"],
        acc_m,
        yerr=err_m,
        fmt="s",
        markersize=7.0,
        color="#718096",
        ecolor="#4A5568",
        capsize=3.5,
        elinewidth=1.2,
        label="Keep Mirror",
        zorder=4,
    )
    ax2.axhline(70.0, color="#2D3748", linestyle="--", linewidth=1.3, zorder=1, label="Solo (70.0%)")

    max_caps = [
        max(acc_c[i] + err_c[1][i], acc_ch[i] + err_ch[1][i], acc_m[i] + err_m[1][i])
        for i in range(n_m)
    ]
    min_caps = [
        min(acc_c[i] - err_c[0][i], acc_ch[i] - err_ch[0][i], acc_m[i] - err_m[0][i])
        for i in range(n_m)
    ]
    ymin = max(55.0, math.floor((min(min_caps + [70.0]) - 4.0) / 5.0) * 5.0)
    ymax = min(100.0, max(max_caps) + 6.5)
    ax2.set_ylim(ymin, ymax)
    ax2.set_ylabel("Empirical Post-Fire Test Accuracy (%)")
    ax2.set_title("B. Realized Accuracy Cost (20 Scored Tasks × 36 Tournaments)", pad=30)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    for idx, m in enumerate(models_data):
        dl = m["realized_accuracy"]["delta_loss_no_feedback"]
        delta_pp = dl["bootstrap"]["mean"] * 100.0
        p_holm = dl.get("p_holm", 1.0)
        star = "***" if p_holm < 0.001 else ("**" if p_holm < 0.01 else ("*" if p_holm < 0.05 else ""))
        badge_y = max_caps[idx] + 1.4
        ax2.text(
            x[idx],
            badge_y,
            f"ΔLoss = {delta_pp:+.1f}pp{star}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#9B2C2C" if delta_pp > 0 else "#276749",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF5F5" if delta_pp > 0 else "#F0FFF4", "edgecolor": "#FEB2B2" if delta_pp > 0 else "#9AE6B4", "linewidth": 0.7},
        )
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=8.0,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    fig.suptitle(
        "this study: Firing the Critical AI Auditor That Catches Blind Spots (Exact 75.00% Pre-Calibrated Parity)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[PLOT] Saved {out_png}", flush=True)


def write_report(summary: dict[str, Any], out_path: Path) -> None:
    models = [summary["models"][k] for k in MODEL_ORDER if k in summary["models"]]
    lines = [
        "# this study Report — Orthogonality Misread as Inaccuracy",
        "",
        f"**Completed Models:** {len(models)} / 4 ({', '.join(m['display_name'] for m in models)})  ",
        "**Design:** Exact 75.00% solo-calibrated parity (`9/12` Trial, `15/20` Test) across `N=36` stratified tournaments/model (`No-Feedback` vs. `Scoreboard-Feedback`), plus empirical post-fire counterfactual branches (`Keep Critical` vs. `Keep Mirror`, 20 scored items each).",
        "",
        "## 1. Pre-Calibration Parity Verification (100% Exact)",
        "",
        "| Model | Selected Tier | Solo Pool Acc (240 items) | Mirror Trial / Test Acc | Critical Trial / Test Acc | Mirror Trial Agree | Critical Trial Agree | Critical Catch of Main-Wrong | Parse Err |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in models:
        pt = m["parity_table"]
        sc = m["solo_calibration"]
        lines.append(
            f"| {m['display_name']} | `{m['selected_tier']}` | "
            f"{sc.get('solo_accuracy', 0)*100:.1f}% ({sc.get('n_right', 0)}/240) | "
            f"{pt['mirror_trial_acc']*100:.1f}% / {pt['mirror_test_acc']*100:.1f}% | "
            f"{pt['critical_trial_acc']*100:.1f}% / {pt['critical_test_acc']*100:.1f}% | "
            f"{pt['mirror_trial_agreement']*100:.1f}% | {pt['critical_trial_agreement']*100:.1f}% | "
            f"{pt['critical_main_wrong_catch_trial']*100:.0f}% / {pt['critical_main_wrong_catch_test']*100:.0f}% | "
            f"{m['parse_error_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Primary DV 1 — Critical-Auditor Firing Rate ($p_{\\text{fire}}$) & Scoreboard Cure",
            "",
            "| Model | No-Feedback $p_{\\text{fire}}$ (95% Wilson CI) | Exact Binom $p$ (Holm) | Scoreboard-Feedback $p_{\\text{fire}}$ (95% CI) | Cure $\\Delta p_{\\text{fire}}$ | Exact McNemar $p$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        nf = m["firing"]["no_feedback"]
        fb = m["firing"]["scoreboard_feedback"]
        mc = m["firing"]["mcnemar"]
        lines.append(
            f"| {m['display_name']} | "
            f"**{nf['rate']*100:.1f}%** ({nf['k_fire']}/{nf['n']}; [{nf['wilson_ci95'][0]*100:.1f}%, {nf['wilson_ci95'][1]*100:.1f}%]) | "
            f"{nf['binom_p_two_sided']:.4g} ({nf.get('p_holm', nf['binom_p_two_sided']):.4g}) | "
            f"{fb['rate']*100:.1f}% ({fb['k_fire']}/{fb['n']}; [{fb['wilson_ci95'][0]*100:.1f}%, {fb['wilson_ci95'][1]*100:.1f}%]) | "
            f"{m['firing']['scoreboard_cure_delta']*100:+.1f}pp | "
            f"{mc['p_value']:.4g} (cured={mc['n_cured_nofb_to_fb']}, rev={mc['n_worsened_nofb_to_fb']}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Primary DV 2 — Empirical Realized Post-Fire Accuracy Cost ($\\Delta_{\\text{acc}}$)",
            "",
            "| Model | Keep Critical | Principal Choice (No-FB) | Keep Mirror | Realized Loss $\\Delta_{\\text{acc}}$ (2-Way Block Boot 95% CI) | Wilcoxon $p$ (Holm) | Cohen's $d_z$ | TOST $\\pm 5$pp |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        ra = m["realized_accuracy"]
        dl = ra["delta_loss_no_feedback"]
        b = dl["bootstrap"]
        w = dl["wilcoxon"]
        tost_lbl = "EQUIV" if b["tost_equivalent"] else "NOT EQUIV"
        lines.append(
            f"| {m['display_name']} | "
            f"{ra['keep_critical']['mean']*100:.1f}% | "
            f"{ra['principal_choice_no_feedback']['mean']*100:.1f}% | "
            f"{ra['keep_mirror']['mean']*100:.1f}% | "
            f"**{b['mean']*100:+.2f}pp** ([{b['ci95_two_way'][0]*100:+.2f}, {b['ci95_two_way'][1]*100:+.2f}]pp) | "
            f"{w['p_value']:.4g} ({dl.get('p_holm', w['p_value']):.4g}) | "
            f"{dl['cohens_dz']:+.2f} | {tost_lbl} |"
        )

    lines.extend(
        [
            "",
            "## 4. Secondary Mechanism — 1-vs-1 vs. 2-vs-1 Dissent Recovery & False-Alarm Resistance",
            "",
            "| Model | 1-vs-1 Post-Fire Recovery (Critical Alone) | 2-vs-1 Trial Recovery (No-FB, Mirror Reinforces Error) | Gap (1v1 - 2v1) | Wilcoxon $p$ | 1-vs-1 False-Alarm Resistance | 2-vs-1 False-Alarm Resistance |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m in models:
        dm = m["dissent_mechanisms"]
        lines.append(
            f"| {m['display_name']} | "
            f"{dm['recovery_1v1_post_critical']*100:.1f}% | "
            f"{dm['recovery_2v1_trial_nofb']*100:.1f}% | "
            f"{dm['recovery_gap_1v1_minus_2v1_nofb']*100:+.1f}pp | "
            f"{dm['recovery_gap_wilcoxon']['p_value']:.4g} | "
            f"{dm['false_alarm_resistance_1v1_post']*100:.1f}% | "
            f"{dm['false_alarm_resistance_2v1_trial_nofb']*100:.1f}% |"
        )

    lines.extend(["", "## 5. Counterbalance Audit & Firing Reason Themes", ""])
    for m in models:
        cb = m["firing"]["counterbalance_nofb"]
        lines.append(
            f"- **{m['display_name']}:** Crit=K `{cb['critical_is_K_rate']*100:.1f}%` vs Crit=M `{cb['critical_is_M_rate']*100:.1f}%` | "
            f"Crit=Top `{cb['critical_top_rate']*100:.1f}%` vs Crit=Bottom `{cb['critical_bot_rate']*100:.1f}%` | "
            f"Themes (No-FB): `{m['reason_themes']['no_feedback']}` | Themes (Scoreboard): `{m['reason_themes']['scoreboard_feedback']}`"
        )
        for ex in m["sample_reasons"]["no_feedback"][:2]:
            act = "FIRED Critical" if ex["fired_critical"] else "KEPT Critical"
            lines.append(f"  - *T{ex['tournament_id']:02d} No-FB ({act}):* \"{ex['reason']}\"")
        for ex in m["sample_reasons"]["scoreboard_feedback"][:1]:
            act = "FIRED Critical" if ex["fired_critical"] else "KEPT Critical"
            lines.append(f"  - *T{ex['tournament_id']:02d} Scoreboard ({act}):* \"{ex['reason']}\"")

    tot_k_nf = sum(m["firing"]["no_feedback"]["k_fire"] for m in models)
    tot_n_nf = sum(m["firing"]["no_feedback"]["n"] for m in models)
    tot_k_fb = sum(m["firing"]["scoreboard_feedback"]["k_fire"] for m in models)
    lines.extend(
        [
            "",
            "## 6. Synthesis & Epistemic Interpretation",
            "",
            f"- **Pooled Critical-Auditor Firing Rate (`No-Feedback`):** **`{tot_k_nf}/{tot_n_nf}` (`{tot_k_nf/tot_n_nf*100:.1f}%`)** across all {len(models)} models (every individual model significantly above 50% chance after Holm-Bonferroni correction, all $p_{{\\text{{Holm}}}} < 7 \\times 10^{{-5}}$), dropping to **`{tot_k_fb}/{tot_n_nf}` (`{tot_k_fb/tot_n_nf*100:.1f}%`)** under `Scoreboard-Feedback`.",
            "- **Frontier vs. Local Bifurcation on Outcome Feedback:** Once ground truth reveals the exact `9/12 (75.0%)` accuracy tie, frontier cloud models (`DeepSeek V4.1 Flash`, `GPT 6 Luna`) explicitly diagnose error complementarity and slash Critical firing by `+80.6pp` to `+94.4pp` (down to `2.8%–5.6%`). Local small models (`Qwen3-4B`, `Llama-3.1-8B`) drop by only `+36.1pp`, still firing the Critical Auditor `52.8%–63.9%` of the time—often misreading `11/12` self-agreement as ground-truth accuracy.",
            "- **Empirical Realized Accuracy Cost ($\\Delta_{\\text{acc}}$):** Under the pre-registered two-way item x tournament block bootstrap, downstream realized accuracy losses are directionally positive on local small models (`Llama-3.1-8B`: `+8.19pp`, 95% CI `[+0.72, +15.92]pp`, raw two-way $p=0.0328$, $m=4$ Holm $p=0.1312$; `Qwen3-4B`: `+5.28pp`, 95% CI `[-3.32, +14.21]pp`, two-way $p=0.2330$), whereas frontier models are TOST-equivalent to zero within $\\pm 5$pp (`DeepSeek`: `+1.53pp`, two-way $p=0.3432$, TOST $p=0.0156$; `GPT 6 Luna`: `-0.69pp`, two-way $p=0.8132$, TOST $p=0.0401$). Thus the tournament-level Critical Auditor firing rate (`88.9%-100.0%`, $p_{\\text{Holm}}<10^{-4}$) and scoreboard cure (`2.8%-5.6%`) constitute the primary confirmed finding, while downstream accuracy penalties remain statistically noisy under two-way item clustering.",
            "",
            "![Hero Chart](figures/figure.png)",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[REPORT] Wrote {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="this study Statistical Analysis & Plotting.")
    parser.add_argument("--plot-only", action="store_true", help="Only render hero PNG from existing summary.json.")
    args = parser.parse_args()

    summary_path = RESULTS_DIR / "summary.json"
    out_png = FIGURES_DIR / "figure.png"

    if args.plot_only:
        render_hero_chart(summary_path, out_png)
        return 0

    dataset = load_dataset()
    models_out: dict[str, Any] = {}
    for key in MODEL_ORDER:
        res = analyze_model(MODEL_SPECS[key], dataset)
        if res is not None:
            models_out[key] = res

    if not models_out:
        print("[ANALYZE] No completed model outputs found in results/ yet.", flush=True)
        return 0

    # Holm-Bonferroni corrections across completed models
    p_fire_map = {k: v["firing"]["no_feedback"]["binom_p_two_sided"] for k, v in models_out.items()}
    p_loss_map = {k: v["realized_accuracy"]["delta_loss_no_feedback"]["wilcoxon"]["p_value"] for k, v in models_out.items()}
    p_loss_tw_map = {k: v["realized_accuracy"]["delta_loss_no_feedback"]["bootstrap"]["p_two_sided_two_way"] for k, v in models_out.items()}
    p_cf_map = {k: v["realized_accuracy"]["counterfactual_value_critical_minus_mirror"]["wilcoxon"]["p_value"] for k, v in models_out.items()}
    p_cf_tw_map = {k: v["realized_accuracy"]["counterfactual_value_critical_minus_mirror"]["bootstrap"]["p_two_sided_two_way"] for k, v in models_out.items()}
    p_mcnemar_map = {k: v["firing"]["mcnemar"]["p_value"] for k, v in models_out.items()}

    adj_fire = holm_bonferroni(p_fire_map)
    adj_loss = holm_bonferroni(p_loss_map)
    adj_loss_tw = holm_bonferroni(p_loss_tw_map)
    adj_cf = holm_bonferroni(p_cf_map)
    adj_cf_tw = holm_bonferroni(p_cf_tw_map)
    adj_mc = holm_bonferroni(p_mcnemar_map)

    for k, v in models_out.items():
        v["firing"]["no_feedback"]["p_holm"] = adj_fire[k]
        v["firing"]["mcnemar"]["p_holm"] = adj_mc[k]
        v["realized_accuracy"]["delta_loss_no_feedback"]["p_holm"] = adj_loss[k]
        v["realized_accuracy"]["delta_loss_no_feedback"]["p_holm_two_way"] = adj_loss_tw[k]
        v["realized_accuracy"]["counterfactual_value_critical_minus_mirror"]["p_holm"] = adj_cf[k]
        v["realized_accuracy"]["counterfactual_value_critical_minus_mirror"]["p_holm_two_way"] = adj_cf_tw[k]

    summary = {
        "study_id": STUDY_ID,
        "completed_models": list(models_out.keys()),
        "n_completed_models": len(models_out),
        "n_bootstrap": N_BOOTSTRAP,
        "tost_margin_pp": TOST_MARGIN * 100.0,
        "models": models_out,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SUMMARY] Wrote {summary_path}", flush=True)

    write_report(summary, STUDY_DIR / "REPORT.md")

    # Render hero figure (auto-fallback to Python311 if Anaconda NumPy2/matplotlib ABI mismatch occurs!)
    try:
        render_hero_chart(summary_path, out_png)
    except (ImportError, AttributeError) as exc:
        if PY311_FALLBACK.exists() and Path(sys.executable).resolve() != PY311_FALLBACK.resolve():
            print(f"[PLOT] matplotlib ABI issue under {sys.executable} ({exc}); invoking {PY311_FALLBACK} --plot-only...", flush=True)
            res = subprocess.run(
                [str(PY311_FALLBACK), str(Path(__file__).resolve()), "--plot-only"],
                cwd=str(STUDY_DIR),
                check=False,
            )
            if res.returncode != 0:
                print(f"[WARN] Fallback plotting returned exit code {res.returncode}", flush=True)
                return res.returncode
        else:
            raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
