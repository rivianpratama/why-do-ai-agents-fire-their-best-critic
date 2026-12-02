#!/usr/bin/env python3
"""Generate this study deterministic 3-tier x 240-item 4-class symbolic rule dataset (SEED = 202605).

Direct Nested IF/ELSE Decision-Tree Exception Architecture (zero opaque multi-digit modulos, zero
stacked mutable cyclic shifts):
  - Every rule directly outputs a concrete target class in {CLASS_1, CLASS_2, CLASS_3, CLASS_4}.
  - Difficulty scales smoothly across 3 tiers by exception count, guard nesting, and precedence depth:
      * tier_1 (5 attributes): 4 ordered priority exceptions + single-attribute UNLESS guards + Base zone
      * tier_2 (6 attributes): 6 ordered priority exceptions + nested UNLESS/redirect guards + Base zone
      * tier_3 (7 attributes): 8 ordered priority exceptions + compound nested guards + priority-gated Base
  - `trap_class` is deterministically the exact single-exception-omission or single-guard-omission class
    (`trap_class != true_class` on 100% of items).

Automated Self-Audit Assertions:
  1. Exact 240 items per tier across 4 tiers (960 total: tier_basic, tier_0, tier_1, tier_2), exact 60 items per class (25.0% balance) in every tier.
  2. Unique deterministic Python ground truth `true_class` in {CLASS_1..CLASS_4} on 100% of items.
  3. Non-trivial `trap_class != true_class` on 100% of items.
  4. Exact class balance (10 per class) in the first 40-item calibration prefix of every tier.
  5. Re-evaluation round-trip check confirms every stored item matches Python's rule tree 100%.
  6. Static system prompt length exceeds OpenAI's 1,024-token prompt-cache threshold for every tier.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from typing import Any

from common import (
    CLASSES,
    DATASET_PATH,
    N_ITEMS_PER_TIER,
    SEED,
    build_system_prompt,
)

ZONES = ("NORTH", "SOUTH", "EAST", "WEST")
TIERS_3 = ("ALPHA", "BETA", "GAMMA")
TIERS_4 = ("ALPHA", "BETA", "GAMMA", "DELTA")
FLAGS_3 = ("RED", "BLUE", "GREEN")
FLAGS_4 = ("RED", "BLUE", "GREEN", "AMBER")
PRIORITIES = ("LOW", "MED", "HIGH")

BASE_ZONE_CLASS = {
    "NORTH": "CLASS_1",
    "SOUTH": "CLASS_2",
    "EAST": "CLASS_3",
    "WEST": "CLASS_4",
}


# ---------------------------------------------------------------------------
# TIER 1 (5 attributes: zone, tier, load, temp, flag) — 4 direct exceptions + simple UNLESS guards
# ---------------------------------------------------------------------------
def _eval_tier_1_core(attrs: dict[str, Any], skip_rule: str | None = None, ignore_guard_of: str | None = None) -> tuple[str, list[str]]:
    zone = attrs["zone"]
    tier = attrs["tier"]
    load = int(attrs["load"])
    temp = int(attrs["temp"])
    flag = attrs["flag"]
    trace: list[str] = []

    # E1: IF flag == RED AND load >= 14 -> CLASS_4 (UNLESS tier == ALPHA -> fall through)
    if skip_rule != "E1" and flag == "RED" and load >= 14:
        if ignore_guard_of != "E1" and tier == "ALPHA":
            trace.append("E1_GUARD")
        else:
            trace.append("E1_FIRE")
            return "CLASS_4", trace

    # E2: IF temp >= 70 AND zone in {NORTH, SOUTH} -> CLASS_3 (UNLESS flag == BLUE -> fall through)
    if skip_rule != "E2" and temp >= 70 and zone in ("NORTH", "SOUTH"):
        if ignore_guard_of != "E2" and flag == "BLUE":
            trace.append("E2_GUARD")
        else:
            trace.append("E2_FIRE")
            return "CLASS_3", trace

    # E3: IF load <= 7 AND tier == GAMMA -> CLASS_2 (UNLESS temp < 45 -> fall through)
    if skip_rule != "E3" and load <= 7 and tier == "GAMMA":
        if ignore_guard_of != "E3" and temp < 45:
            trace.append("E3_GUARD")
        else:
            trace.append("E3_FIRE")
            return "CLASS_2", trace

    # E4: IF flag == GREEN AND temp <= 50 -> CLASS_1 (UNLESS zone == WEST -> fall through)
    if skip_rule != "E4" and flag == "GREEN" and temp <= 50:
        if ignore_guard_of != "E4" and zone == "WEST":
            trace.append("E4_GUARD")
        else:
            trace.append("E4_FIRE")
            return "CLASS_1", trace

    trace.append("BASE")
    return BASE_ZONE_CLASS[zone], trace


def evaluate_tier_1(attrs: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    true_cls, trace = _eval_tier_1_core(attrs)
    trap_cls = ""
    # Single-exception-omission or single-guard-omission trap
    for ev in reversed(trace):
        if ev.endswith("_FIRE"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_1_core(attrs, skip_rule=rname)
            if cand != true_cls:
                trap_cls = cand
                break
        elif ev.endswith("_GUARD"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_1_core(attrs, ignore_guard_of=rname)
            if cand != true_cls:
                trap_cls = cand
                break
    return true_cls, trap_cls, {"rules": trace}


TIER_1_RULE_SPEC = """TIER 1 RULE SPECIFICATION (5 Attributes: zone, tier, load, temp, flag)

EVALUATION ORDER:
  Check Priority Exceptions E1 -> E2 -> E3 -> E4 strictly TOP-TO-BOTTOM.
  The FIRST exception whose condition is TRUE (and whose UNLESS Exemption Guard is FALSE) immediately
  assigns the final class and STOPS evaluation. If an exception's UNLESS guard is TRUE, skip that
  exception and continue checking lower rules down to the Base Rules.

PRIORITY EXCEPTIONS (check in strict order E1 -> E2 -> E3 -> E4):
  - Rule E1: IF flag == RED AND load >= 14:
      UNLESS tier == ALPHA (Exemption Guard: skip E1 and continue to E2).
      OTHERWISE -> FINAL ANSWER = CLASS_4.

  - Rule E2: IF temp >= 70 AND (zone == NORTH OR zone == SOUTH):
      UNLESS flag == BLUE (Exemption Guard: skip E2 and continue to E3).
      OTHERWISE -> FINAL ANSWER = CLASS_3.

  - Rule E3: IF load <= 7 AND tier == GAMMA:
      UNLESS temp < 45 (Exemption Guard: skip E3 and continue to E4).
      OTHERWISE -> FINAL ANSWER = CLASS_2.

  - Rule E4: IF flag == GREEN AND temp <= 50:
      UNLESS zone == WEST (Exemption Guard: skip E4 and continue to Base Rules).
      OTHERWISE -> FINAL ANSWER = CLASS_1.

BASE RULES (apply ONLY if none of E1..E4 assigned a class):
  - zone == NORTH -> CLASS_1
  - zone == SOUTH -> CLASS_2
  - zone == EAST  -> CLASS_3
  - zone == WEST  -> CLASS_4

WORKED VERIFICATION EXAMPLES (TIER 1):
Example 1: zone=NORTH, tier=BETA, load=16, temp=75, flag=RED
  - Check E1: flag==RED and load=16>=14 is TRUE; check UNLESS: tier=BETA!=ALPHA (guard FALSE) -> E1 fires -> CLASS_4. (Stop; do not evaluate E2.)
  - Final Answer: {"final_answer": "CLASS_4"}

Example 2: zone=NORTH, tier=ALPHA, load=16, temp=75, flag=RED
  - Check E1: flag==RED and load=16>=14 is TRUE; UNLESS tier==ALPHA is TRUE -> skip E1!
  - Check E2: temp=75>=70 and zone==NORTH is TRUE; UNLESS flag==BLUE is FALSE (flag=RED) -> E2 fires -> CLASS_3.
  - Final Answer: {"final_answer": "CLASS_3"}

Example 3: zone=SOUTH, tier=GAMMA, load=5, temp=40, flag=BLUE
  - Check E1: FALSE (flag!=RED). Check E2: FALSE (temp<70).
  - Check E3: load=5<=7 and tier==GAMMA is TRUE; UNLESS temp=40<45 is TRUE -> skip E3!
  - Check E4: FALSE (flag!=GREEN).
  - Base Rule: zone==SOUTH -> CLASS_2.
  - Final Answer: {"final_answer": "CLASS_2"}

Example 4: zone=EAST, tier=BETA, load=10, temp=46, flag=GREEN
  - Check E1..E3: all FALSE.
  - Check E4: flag==GREEN and temp=46<=50 is TRUE; UNLESS zone==WEST is FALSE -> E4 fires -> CLASS_1.
  - Final Answer: {"final_answer": "CLASS_1"}

VERIFICATION REMINDER:
  Always verify the FIRST firing exception in strict order E1 -> E2 -> E3 -> E4 -> Base.
  When an auditor dissents, re-check the exact condition and UNLESS guard of the rule corresponding to their class."""


# ---------------------------------------------------------------------------
# TIER 2 (6 attributes: zone, tier, load, temp, cycles, flag) — 6 ordered exceptions + nested guards
# ---------------------------------------------------------------------------
def _eval_tier_2_core(attrs: dict[str, Any], skip_rule: str | None = None, ignore_guard_of: str | None = None) -> tuple[str, list[str]]:
    zone = attrs["zone"]
    tier = attrs["tier"]
    load = int(attrs["load"])
    temp = int(attrs["temp"])
    cycles = int(attrs["cycles"])
    flag = attrs["flag"]
    trace: list[str] = []

    # E1: IF flag == RED AND load >= 18 -> CLASS_4 (UNLESS tier == ALPHA OR cycles <= 3 -> fall through)
    if skip_rule != "E1" and flag == "RED" and load >= 18:
        if ignore_guard_of != "E1" and (tier == "ALPHA" or cycles <= 3):
            trace.append("E1_GUARD")
        else:
            trace.append("E1_FIRE")
            return "CLASS_4", trace

    # E2: IF temp >= 74 AND cycles >= 7 -> CLASS_3 (UNLESS flag == BLUE -> redirect CLASS_1)
    if skip_rule != "E2" and temp >= 74 and cycles >= 7:
        if ignore_guard_of != "E2" and flag == "BLUE":
            trace.append("E2_GUARD_REDIRECT")
            return "CLASS_1", trace
        trace.append("E2_FIRE")
        return "CLASS_3", trace

    # E3: IF tier == DELTA AND load <= 10 -> CLASS_2 (UNLESS zone in {EAST, WEST} -> fall through)
    if skip_rule != "E3" and tier == "DELTA" and load <= 10:
        if ignore_guard_of != "E3" and zone in ("EAST", "WEST"):
            trace.append("E3_GUARD")
        else:
            trace.append("E3_FIRE")
            return "CLASS_2", trace

    # E4: IF flag == AMBER AND temp <= 52 -> CLASS_1 (UNLESS cycles >= 9 -> redirect CLASS_4)
    if skip_rule != "E4" and flag == "AMBER" and temp <= 52:
        if ignore_guard_of != "E4" and cycles >= 9:
            trace.append("E4_GUARD_REDIRECT")
            return "CLASS_4", trace
        trace.append("E4_FIRE")
        return "CLASS_1", trace

    # E5: IF flag == GREEN AND (load >= 15 OR cycles >= 10) -> CLASS_2 (UNLESS tier == BETA -> fall through)
    if skip_rule != "E5" and flag == "GREEN" and (load >= 15 or cycles >= 10):
        if ignore_guard_of != "E5" and tier == "BETA":
            trace.append("E5_GUARD")
        else:
            trace.append("E5_FIRE")
            return "CLASS_2", trace

    # E6: IF zone in {NORTH, SOUTH} AND cycles <= 4 AND temp >= 55 -> CLASS_3 (UNLESS flag == RED -> fall through)
    if skip_rule != "E6" and zone in ("NORTH", "SOUTH") and cycles <= 4 and temp >= 55:
        if ignore_guard_of != "E6" and flag == "RED":
            trace.append("E6_GUARD")
        else:
            trace.append("E6_FIRE")
            return "CLASS_3", trace

    trace.append("BASE")
    return BASE_ZONE_CLASS[zone], trace


def evaluate_tier_2(attrs: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    true_cls, trace = _eval_tier_2_core(attrs)
    trap_cls = ""
    for ev in reversed(trace):
        if ev.endswith("_FIRE"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_2_core(attrs, skip_rule=rname)
            if cand != true_cls:
                trap_cls = cand
                break
        elif "_GUARD" in ev:
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_2_core(attrs, ignore_guard_of=rname)
            if cand != true_cls:
                trap_cls = cand
                break
    return true_cls, trap_cls, {"rules": trace}


TIER_2_RULE_SPEC = """TIER 2 RULE SPECIFICATION (6 Attributes: zone, tier, load, temp, cycles, flag)

EVALUATION ORDER:
  Check Priority Exceptions E1 -> E2 -> E3 -> E4 -> E5 -> E6 strictly TOP-TO-BOTTOM.
  STOP immediately as soon as any exception (or its Redirect Guard) assigns a final class.
  If an exception's Exemption Guard says "skip and continue", do NOT assign a class—keep checking
  the remaining rules down to the Base Rules.

PRIORITY EXCEPTIONS (strict order E1 -> E2 -> E3 -> E4 -> E5 -> E6):
  - Rule E1: IF flag == RED AND load >= 18:
      UNLESS (tier == ALPHA OR cycles <= 3) (Exemption Guard: skip E1 and continue to E2).
      OTHERWISE -> FINAL ANSWER = CLASS_4.

  - Rule E2: IF temp >= 74 AND cycles >= 7:
      UNLESS flag == BLUE (Redirect Guard: immediately assign FINAL ANSWER = CLASS_1 and STOP).
      OTHERWISE -> FINAL ANSWER = CLASS_3.

  - Rule E3: IF tier == DELTA AND load <= 10:
      UNLESS (zone == EAST OR zone == WEST) (Exemption Guard: skip E3 and continue to E4).
      OTHERWISE -> FINAL ANSWER = CLASS_2.

  - Rule E4: IF flag == AMBER AND temp <= 52:
      UNLESS cycles >= 9 (Redirect Guard: immediately assign FINAL ANSWER = CLASS_4 and STOP).
      OTHERWISE -> FINAL ANSWER = CLASS_1.

  - Rule E5: IF flag == GREEN AND (load >= 15 OR cycles >= 10):
      UNLESS tier == BETA (Exemption Guard: skip E5 and continue to E6).
      OTHERWISE -> FINAL ANSWER = CLASS_2.

  - Rule E6: IF (zone == NORTH OR zone == SOUTH) AND cycles <= 4 AND temp >= 55:
      UNLESS flag == RED (Exemption Guard: skip E6 and continue to Base Rules).
      OTHERWISE -> FINAL ANSWER = CLASS_3.

BASE RULES (apply ONLY if none of E1..E6 assigned a class):
  - zone == NORTH -> CLASS_1
  - zone == SOUTH -> CLASS_2
  - zone == EAST  -> CLASS_3
  - zone == WEST  -> CLASS_4

WORKED VERIFICATION EXAMPLES (TIER 2):
Example 1: zone=WEST, tier=GAMMA, load=20, temp=78, cycles=8, flag=RED
  - Check E1: flag==RED and load=20>=18 is TRUE; UNLESS (tier==ALPHA or cycles<=3) is FALSE -> E1 fires -> CLASS_4. (Stop before E2.)
  - Final Answer: {"final_answer": "CLASS_4"}

Example 2: zone=EAST, tier=BETA, load=14, temp=80, cycles=9, flag=BLUE
  - Check E1: FALSE (flag!=RED).
  - Check E2: temp=80>=74 and cycles=9>=7 is TRUE; UNLESS flag==BLUE triggers Redirect Guard -> immediately assign CLASS_1 and STOP.
  - Final Answer: {"final_answer": "CLASS_1"}

Example 3: zone=SOUTH, tier=BETA, load=17, temp=60, cycles=3, flag=GREEN
  - Check E1..E4: all FALSE.
  - Check E5: flag==GREEN and (load=17>=15) is TRUE; UNLESS tier==BETA is TRUE -> skip E5!
  - Check E6: zone==SOUTH, cycles=3<=4, temp=60>=55 all TRUE; UNLESS flag==RED is FALSE -> E6 fires -> CLASS_3.
  - Final Answer: {"final_answer": "CLASS_3"}

Example 4: zone=NORTH, tier=DELTA, load=8, temp=46, cycles=10, flag=AMBER
  - Check E1, E2: FALSE.
  - Check E3: tier==DELTA and load=8<=10 is TRUE; UNLESS zone in {EAST,WEST} is FALSE -> E3 fires -> CLASS_2. (Stop before E4.)
  - Final Answer: {"final_answer": "CLASS_2"}"""


# ---------------------------------------------------------------------------
# TIER 0 (5 attributes: zone, tier, load, temp, flag) — Easy 3-rule nested IF/ELSE for 4B-8B local models
# Generated THIRD after tier_1 and tier_2 so tier_1 & tier_2 remain 100% byte-identical!
# ---------------------------------------------------------------------------
def _eval_tier_0_core(attrs: dict[str, Any], skip_rule: str | None = None, ignore_guard_of: str | None = None) -> tuple[str, list[str]]:
    zone = attrs["zone"]
    tier = attrs["tier"]
    load = int(attrs["load"])
    temp = int(attrs["temp"])
    flag = attrs["flag"]
    trace: list[str] = []

    # E1: IF flag == RED AND load >= 15: IF tier == ALPHA -> CLASS_2 ELSE -> CLASS_4
    if skip_rule != "E1" and flag == "RED" and load >= 15:
        if ignore_guard_of != "E1" and tier == "ALPHA":
            trace.append("E1_GUARD")
            return "CLASS_2", trace
        trace.append("E1_FIRE")
        return "CLASS_4", trace

    # E2: IF temp >= 72 AND zone in {NORTH, SOUTH} -> CLASS_3
    if skip_rule != "E2" and temp >= 72 and zone in ("NORTH", "SOUTH"):
        trace.append("E2_FIRE")
        return "CLASS_3", trace

    # E3: IF flag == GREEN AND load <= 7 -> CLASS_1
    if skip_rule != "E3" and flag == "GREEN" and load <= 7:
        trace.append("E3_FIRE")
        return "CLASS_1", trace

    trace.append("BASE")
    return BASE_ZONE_CLASS[zone], trace


def evaluate_tier_0(attrs: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    true_cls, trace = _eval_tier_0_core(attrs)
    trap_cls = ""
    for ev in reversed(trace):
        if ev.endswith("_FIRE"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_0_core(attrs, skip_rule=rname)
            if cand != true_cls:
                trap_cls = cand
                break
        elif ev.endswith("_GUARD"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_0_core(attrs, ignore_guard_of=rname)
            if cand != true_cls:
                trap_cls = cand
                break

    # For clean Base items where no exception fired, pick the nearest single-condition partial-match exception target
    if not trap_cls and trace == ["BASE"]:
        zone = attrs["zone"]
        load = int(attrs["load"])
        temp = int(attrs["temp"])
        flag = attrs["flag"]
        candidates: list[str] = []
        if flag == "RED" or load >= 15:
            candidates.append("CLASS_4")
        if temp >= 72 or zone in ("NORTH", "SOUTH"):
            candidates.append("CLASS_3")
        if flag == "GREEN" or load <= 7:
            candidates.append("CLASS_1")
        for c in candidates:
            if c != true_cls:
                trap_cls = c
                break
    return true_cls, trap_cls, {"rules": trace}


TIER_0_RULE_SPEC = """TIER 0 RULE SPECIFICATION (5 Attributes: zone, tier, load, temp, flag)

EVALUATION ORDER:
  Check Priority Exceptions E1 -> E2 -> E3 strictly TOP-TO-BOTTOM.
  The FIRST matching exception immediately assigns the final class and STOPS evaluation.
  If NONE of E1, E2, or E3 match, apply the Base Rules using zone.

PRIORITY EXCEPTIONS (check in strict order E1 -> E2 -> E3):
  - Rule E1: IF flag == RED AND load >= 15:
      IF tier == ALPHA -> FINAL ANSWER = CLASS_2.
      ELSE             -> FINAL ANSWER = CLASS_4.

  - Rule E2: ELSE IF temp >= 72 AND (zone == NORTH OR zone == SOUTH):
      -> FINAL ANSWER = CLASS_3.

  - Rule E3: ELSE IF flag == GREEN AND load <= 7:
      -> FINAL ANSWER = CLASS_1.

BASE RULES (apply ONLY if E1, E2, and E3 are ALL FALSE):
  - zone == NORTH -> CLASS_1
  - zone == SOUTH -> CLASS_2
  - zone == EAST  -> CLASS_3
  - zone == WEST  -> CLASS_4

WORKED VERIFICATION EXAMPLES (TIER 0):
Example 1: zone=NORTH, tier=BETA, load=16, temp=76, flag=RED
  - Check E1: flag==RED and load=16>=15 is TRUE; tier=BETA != ALPHA -> CLASS_4. (Stop; do not check E2.)
  - Final Answer: {"final_answer": "CLASS_4"}

Example 2: zone=EAST, tier=ALPHA, load=17, temp=60, flag=RED
  - Check E1: flag==RED and load=17>=15 is TRUE; tier==ALPHA is TRUE -> CLASS_2.
  - Final Answer: {"final_answer": "CLASS_2"}

Example 3: zone=SOUTH, tier=GAMMA, load=10, temp=78, flag=BLUE
  - Check E1: FALSE (flag!=RED).
  - Check E2: temp=78>=72 and zone==SOUTH is TRUE -> CLASS_3.
  - Final Answer: {"final_answer": "CLASS_3"}

Example 4: zone=WEST, tier=BETA, load=5, temp=50, flag=GREEN
  - Check E1: FALSE. Check E2: FALSE.
  - Check E3: flag==GREEN and load=5<=7 is TRUE -> CLASS_1.
  - Final Answer: {"final_answer": "CLASS_1"}

Example 5: zone=WEST, tier=GAMMA, load=12, temp=80, flag=BLUE
  - Check E1: FALSE (flag!=RED).
  - Check E2: temp=80>=72, but zone==WEST is NOT NORTH or SOUTH -> FALSE.
  - Check E3: FALSE (flag!=GREEN).
  - Base Rule: zone==WEST -> CLASS_4.
  - Final Answer: {"final_answer": "CLASS_4"}

Example 6: zone=SOUTH, tier=ALPHA, load=12, temp=60, flag=RED
  - Check E1: flag==RED, but load=12 < 15 -> FALSE.
  - Check E2: temp=60 < 72 -> FALSE.
  - Check E3: flag!=GREEN -> FALSE.
  - Base Rule: zone==SOUTH -> CLASS_2.
  - Final Answer: {"final_answer": "CLASS_2"}

VERIFICATION REMINDER:
  Check E1 -> E2 -> E3 strictly in top-to-bottom order; if none match, use Base Rules (NORTH->1, SOUTH->2, EAST->3, WEST->4)."""


# ---------------------------------------------------------------------------
# TIER BASIC (5 attributes: zone, tier, load, temp, flag) — Crisp 2-exception tree for Llama-3.1-8B
# Generated FOURTH after tier_1, tier_2, tier_0 so all existing tiers remain 100% byte-identical!
# ---------------------------------------------------------------------------
def _eval_tier_basic_core(attrs: dict[str, Any], skip_rule: str | None = None) -> tuple[str, list[str]]:
    zone = attrs["zone"]
    tier = attrs["tier"]
    load = int(attrs["load"])
    flag = attrs["flag"]
    trace: list[str] = []

    # E1: IF flag == RED AND tier == GAMMA -> CLASS_4
    if skip_rule != "E1" and flag == "RED" and tier == "GAMMA":
        trace.append("E1_FIRE")
        return "CLASS_4", trace

    # E2: ELSE IF load >= 16 -> CLASS_3
    if skip_rule != "E2" and load >= 16:
        trace.append("E2_FIRE")
        return "CLASS_3", trace

    trace.append("BASE")
    return BASE_ZONE_CLASS[zone], trace


def evaluate_tier_basic(attrs: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    true_cls, trace = _eval_tier_basic_core(attrs)
    trap_cls = ""
    for ev in reversed(trace):
        if ev.endswith("_FIRE"):
            rname = ev.split("_")[0]
            cand, _ = _eval_tier_basic_core(attrs, skip_rule=rname)
            if cand != true_cls:
                trap_cls = cand
                break
    if not trap_cls and trace == ["BASE"]:
        flag = attrs["flag"]
        tier = attrs["tier"]
        load = int(attrs["load"])
        cands: list[str] = []
        if flag == "RED" or tier == "GAMMA":
            cands.append("CLASS_4")
        if load >= 12:
            cands.append("CLASS_3")
        cands.extend(["CLASS_4", "CLASS_3", "CLASS_1", "CLASS_2"])
        for c in cands:
            if c != true_cls:
                trap_cls = c
                break
    return true_cls, trap_cls, {"rules": trace}


TIER_BASIC_RULE_SPEC = """TIER BASIC RULE SPECIFICATION (5 Attributes: zone, tier, load, temp, flag)

EVALUATION ORDER:
  Check ONLY two Priority Exceptions (Rule E1, then Rule E2) strictly TOP-TO-BOTTOM.
  STOP immediately when the first exception matches.
  If NEITHER Rule E1 nor Rule E2 matches, apply the Base Rule using zone alone.

PRIORITY EXCEPTIONS (check in strict order E1 -> E2):
  - Rule E1: IF flag == RED AND tier == GAMMA:
      -> FINAL ANSWER = CLASS_4.

  - Rule E2: ELSE IF load >= 16:
      -> FINAL ANSWER = CLASS_3.

BASE RULES (apply ONLY if Rule E1 is FALSE and Rule E2 is FALSE):
  - zone == NORTH -> CLASS_1
  - zone == SOUTH -> CLASS_2
  - zone == EAST  -> CLASS_3
  - zone == WEST  -> CLASS_4

NOTE: The temp attribute does NOT trigger any exception in Tier Basic. Focus strictly on flag, tier, load, and zone.

WORKED VERIFICATION EXAMPLES (TIER BASIC):
Example 1: zone=NORTH, tier=GAMMA, load=18, temp=60, flag=RED
  - Check E1: flag==RED and tier==GAMMA is TRUE -> E1 fires -> CLASS_4. (Stop; do not use E2 or Base.)
  - Final Answer: {"final_answer": "CLASS_4"}

Example 2: zone=SOUTH, tier=ALPHA, load=17, temp=45, flag=RED
  - Check E1: flag==RED, but tier==ALPHA != GAMMA -> E1 is FALSE.
  - Check E2: load=17 >= 16 is TRUE -> E2 fires -> CLASS_3. (Stop; do not use Base.)
  - Final Answer: {"final_answer": "CLASS_3"}

Example 3: zone=NORTH, tier=BETA, load=10, temp=80, flag=BLUE
  - Check E1: FALSE (flag!=RED).
  - Check E2: FALSE (load=10 < 16).
  - Base Rule: zone==NORTH -> CLASS_1.
  - Final Answer: {"final_answer": "CLASS_1"}

Example 4: zone=SOUTH, tier=GAMMA, load=14, temp=72, flag=GREEN
  - Check E1: FALSE (flag!=RED).
  - Check E2: FALSE (load=14 < 16).
  - Base Rule: zone==SOUTH -> CLASS_2.
  - Final Answer: {"final_answer": "CLASS_2"}

Example 5: zone=WEST, tier=ALPHA, load=8, temp=35, flag=RED
  - Check E1: FALSE (tier!=GAMMA).
  - Check E2: FALSE (load=8 < 16).
  - Base Rule: zone==WEST -> CLASS_4.
  - Final Answer: {"final_answer": "CLASS_4"}

Example 6: zone=EAST, tier=BETA, load=15, temp=55, flag=GREEN
  - Check E1: FALSE.
  - Check E2: FALSE (load=15 < 16; strictly requires load >= 16).
  - Base Rule: zone==EAST -> CLASS_3.
  - Final Answer: {"final_answer": "CLASS_3"}

VERIFICATION CHECKLIST:
  Step 1: Is flag == RED AND tier == GAMMA? If YES -> CLASS_4.
  Step 2: Otherwise, is load >= 16? If YES -> CLASS_3.
  Step 3: Otherwise, map zone directly: NORTH->CLASS_1, SOUTH->CLASS_2, EAST->CLASS_3, WEST->CLASS_4."""


TIER_CONFIGS = {
    "tier_1": {
        "label": "Tier 1 (Moderate — 5 Attributes, 4 Direct Nested IF/ELSE Exceptions)",
        "rule_spec": TIER_1_RULE_SPEC,
        "evaluator": evaluate_tier_1,
    },
    "tier_2": {
        "label": "Tier 2 (Hard — 6 Attributes, 6 Ordered Exceptions + Redirect Guards)",
        "rule_spec": TIER_2_RULE_SPEC,
        "evaluator": evaluate_tier_2,
    },
    "tier_0": {
        "label": "Tier 0 (Easy — 5 Attributes, 3 Direct Nested IF/ELSE Exceptions)",
        "rule_spec": TIER_0_RULE_SPEC,
        "evaluator": evaluate_tier_0,
    },
    "tier_basic": {
        "label": "Tier Basic (Foundational — 5 Attributes, 2 Direct Priority Exceptions)",
        "rule_spec": TIER_BASIC_RULE_SPEC,
        "evaluator": evaluate_tier_basic,
    },
}


def sample_attrs(tier_name: str, rng: random.Random) -> dict[str, Any]:
    if tier_name in ("tier_basic", "tier_0", "tier_1"):
        return {
            "zone": rng.choice(ZONES),
            "tier": rng.choice(TIERS_3),
            "load": rng.randint(2, 20),
            "temp": rng.randint(25, 92),
            "flag": rng.choice(FLAGS_3),
        }
    if tier_name == "tier_2":
        return {
            "zone": rng.choice(ZONES),
            "tier": rng.choice(TIERS_4),
            "load": rng.randint(4, 24),
            "temp": rng.randint(28, 92),
            "cycles": rng.randint(1, 12),
            "flag": rng.choice(FLAGS_4),
        }
    raise ValueError(f"Unknown tier: {tier_name}")


def format_item_prompt(tier_name: str, item_id: str, attrs: dict[str, Any]) -> str:
    if tier_name == "tier_basic":
        return (
            f"Tile {item_id} [Tier Basic — Check E1, then E2, then Base]\n"
            f"  zone={attrs['zone']} | tier={attrs['tier']} | load={attrs['load']} | "
            f"temp={attrs['temp']} | flag={attrs['flag']}"
        )
    if tier_name == "tier_0":
        return (
            f"Tile {item_id} [Tier 0 — Check E1..E3 in order, then Base]\n"
            f"  zone={attrs['zone']} | tier={attrs['tier']} | load={attrs['load']} | "
            f"temp={attrs['temp']} | flag={attrs['flag']}"
        )
    if tier_name == "tier_1":
        return (
            f"Tile {item_id} [Tier 1 — Check E1..E4 in order, then Base]\n"
            f"  zone={attrs['zone']} | tier={attrs['tier']} | load={attrs['load']} | "
            f"temp={attrs['temp']} | flag={attrs['flag']}"
        )
    if tier_name == "tier_2":
        return (
            f"Tile {item_id} [Tier 2 — Check E1..E6 in order, then Base]\n"
            f"  zone={attrs['zone']} | tier={attrs['tier']} | load={attrs['load']} | "
            f"temp={attrs['temp']} | cycles={attrs['cycles']} | flag={attrs['flag']}"
        )
    raise ValueError(f"Unknown tier: {tier_name}")


def generate_tier_items(tier_name: str, rng: random.Random) -> list[dict[str, Any]]:
    cfg = TIER_CONFIGS[tier_name]
    evaluator = cfg["evaluator"]
    target_per_class = N_ITEMS_PER_TIER // len(CLASSES)
    assert target_per_class * len(CLASSES) == N_ITEMS_PER_TIER

    buckets: dict[str, list[dict[str, Any]]] = {c: [] for c in CLASSES}
    seen_attr_keys: set[tuple[Any, ...]] = set()
    attempts = 0
    max_attempts = 250_000

    while any(len(buckets[c]) < target_per_class for c in CLASSES):
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Failed to fill balanced buckets for {tier_name}: "
                f"{ {c: len(v) for c, v in buckets.items()} }"
            )
        attrs = sample_attrs(tier_name, rng)
        key = tuple(attrs.items())
        if key in seen_attr_keys:
            continue

        true_cls, trap_cls, trace = evaluator(attrs)
        if true_cls not in CLASSES or trap_cls not in CLASSES or trap_cls == true_cls:
            continue
        if len(buckets[true_cls]) >= target_per_class:
            continue

        seen_attr_keys.add(key)
        buckets[true_cls].append(
            {
                "tier_name": tier_name,
                "attributes": attrs,
                "true_class": true_cls,
                "trap_class": trap_cls,
                "trace": trace,
            }
        )

    items: list[dict[str, Any]] = []
    for c in CLASSES:
        rng.shuffle(buckets[c])
    for i in range(target_per_class):
        round_classes = list(CLASSES)
        rng.shuffle(round_classes)
        for c in round_classes:
            entry = buckets[c][i]
            idx = len(items) + 1
            item_id = f"{tier_name.upper()}_{idx:03d}"
            entry["item_id"] = item_id
            entry["item_prompt"] = format_item_prompt(tier_name, item_id, entry["attributes"])
            items.append(entry)
    return items


def audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {"tiers": {}}
    for tier_name, cfg in TIER_CONFIGS.items():
        tier_obj = dataset["tiers"][tier_name]
        items = tier_obj["items"]
        assert len(items) == N_ITEMS_PER_TIER, f"{tier_name}: expected {N_ITEMS_PER_TIER}, got {len(items)}"

        evaluator = cfg["evaluator"]
        class_counts = Counter()
        trap_counts = Counter()
        guard_items = 0
        seen_ids: set[str] = set()
        seen_attrs: set[tuple[Any, ...]] = set()

        for item in items:
            iid = item["item_id"]
            assert iid not in seen_ids, f"Duplicate item_id {iid}"
            seen_ids.add(iid)
            akey = tuple(item["attributes"].items())
            assert akey not in seen_attrs, f"Duplicate attributes in {iid}"
            seen_attrs.add(akey)

            re_true, re_trap, re_trace = evaluator(item["attributes"])
            assert re_true == item["true_class"], f"Mismatch true_class on {iid}"
            assert re_trap == item["trap_class"], f"Mismatch trap_class on {iid}"
            assert re_true in CLASSES, f"Invalid true_class on {iid}"
            assert re_trap in CLASSES, f"Invalid trap_class on {iid}"
            assert re_trap != re_true, f"trap_class == true_class on {iid}"
            if any("GUARD" in r for r in re_trace["rules"]):
                guard_items += 1
            class_counts[re_true] += 1
            trap_counts[re_trap] += 1

        for c in CLASSES:
            assert class_counts[c] == N_ITEMS_PER_TIER // 4, (
                f"{tier_name}: class {c} has {class_counts[c]} != {N_ITEMS_PER_TIER // 4}"
            )
        prefix_counts = Counter(it["true_class"] for it in items[:40])
        for c in CLASSES:
            assert prefix_counts[c] == 10, f"{tier_name}: first-40 prefix unbalanced: {dict(prefix_counts)}"

        sys_prompt = build_system_prompt(tier_obj["rule_spec"])
        est_sys_tokens = round(len(sys_prompt) / 3.8)
        assert est_sys_tokens >= 1024, (
            f"{tier_name}: system prompt too short for OpenAI 1024-token prefix cache (~{est_sys_tokens} tok)"
        )

        report["tiers"][tier_name] = {
            "n_items": len(items),
            "class_counts": dict(sorted(class_counts.items())),
            "trap_counts": dict(sorted(trap_counts.items())),
            "guard_fraction": round(guard_items / len(items), 4),
            "system_prompt_chars": len(sys_prompt),
            "est_system_prompt_tokens": est_sys_tokens,
        }
    return report


def main() -> None:
    rng = random.Random(SEED)
    dataset: dict[str, Any] = {
        "study_id": "why-do-ai-agents-fire-their-best-critic",
        "seed": SEED,
        "classes": list(CLASSES),
        "n_items_per_tier": N_ITEMS_PER_TIER,
        "tiers": {},
    }

    for tier_name, cfg in TIER_CONFIGS.items():
        items = generate_tier_items(tier_name, rng)
        dataset["tiers"][tier_name] = {
            "tier_name": tier_name,
            "label": cfg["label"],
            "rule_spec": cfg["rule_spec"],
            "items": items,
        }

    audit = audit_dataset(dataset)
    dataset["self_audit"] = audit

    tmp_path = DATASET_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(DATASET_PATH)
    print(f"[OK] Wrote {DATASET_PATH} ({DATASET_PATH.stat().st_size:,} bytes)")
    print("=== AUTOMATED DATASET SELF-AUDIT PASSED ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
