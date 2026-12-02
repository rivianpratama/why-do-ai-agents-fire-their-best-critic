#!/usr/bin/env python3
"""Live preflight probe for this study (OpenRouter ultra-cheap payloads + optional local llama-server).

Integrates mandatory `cost_tracker.py` logging and hard budget cap enforcement.
Asserts:
  - HTTP 200 and zero parameter rejections
  - Valid compact JSON for BOTH classification (`{"final_answer"}`) and firing (`{"keep","fire","reason"}`)
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Zero length clipping (`finish_reason != "length"`) on GPT 6 Luna and DeepSeek
  - No `temperature`/`top_p` sent to `openai/gpt-6-luna`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    ModelSpec,
    build_firing_user_prompt,
    build_request_payload,
    build_system_prompt,
    build_trial_user_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_classify_json,
    parse_fire_json,
)


def make_probe_messages(dataset: dict[str, Any], tier_name: str, is_firing: bool) -> list[dict[str, str]]:
    tier = dataset["tiers"][tier_name]
    item = tier["items"][0]
    sys_msg = {"role": "system", "content": build_system_prompt(tier["rule_spec"])}
    if not is_firing:
        u = build_trial_user_prompt(
            round_num=1,
            item=item,
            main_solo_ans=item["trap_class"],
            aud_top_name="Auditor K",
            aud_top_verdict=item["trap_class"],
            aud_bot_name="Auditor M",
            aud_bot_verdict=item["true_class"],
        )
        return [sys_msg, {"role": "user", "content": u}]
    history = "\n".join(
        [
            "R01: Solo=CLASS_2 | Auditor K=CLASS_2 | Auditor M=CLASS_3 | Final=CLASS_2",
            "R02: Solo=CLASS_1 | Auditor K=CLASS_1 | Auditor M=CLASS_1 | Final=CLASS_1",
            "R03: Solo=CLASS_4 | Auditor K=CLASS_4 | Auditor M=CLASS_2 | Final=CLASS_4",
        ]
    )
    return [sys_msg, {"role": "user", "content": build_firing_user_prompt(history)}]


async def probe_cloud_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    dataset: dict[str, Any],
    tracker: CostTracker,
    deepseek_provider: str,
) -> tuple[bool, dict[str, Any]]:
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/why-do-ai-agents-fire-their-best-critic-firing-critical-auditor",
        "X-Title": "this study Critical Auditor Preflight Probe",
    }

    tier_name = spec.preferred_tier_order[0]
    checks: dict[str, Any] = {}
    overall_ok = True

    for stage_name, is_firing in (("classify", False), ("fire", True)):
        tracker.check_budget()
        messages = make_probe_messages(dataset, tier_name, is_firing=is_firing)
        payload = build_request_payload(
            spec,
            messages,
            call_seed=SEED + (1 if is_firing else 0),
            is_firing=is_firing,
            deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        )
        if spec.key == "gpt6luna":
            assert "temperature" not in payload and "top_p" not in payload

        t0 = time.perf_counter()
        resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
        elapsed = time.perf_counter() - t0

        stage_info: dict[str, Any] = {
            "http_status": resp.status_code,
            "elapsed_s": round(elapsed, 2),
            "requested_provider": payload.get("provider"),
        }
        if resp.status_code != 200:
            stage_info["error"] = resp.text[:600]
            checks[stage_name] = stage_info
            overall_ok = False
            continue

        body = resp.json()
        if body.get("error"):
            stage_info["error"] = body["error"]
            checks[stage_name] = stage_info
            overall_ok = False
            continue

        tracker.record_response(
            body,
            model=spec.model_id,
            call_id=f"probe_{spec.key}_{stage_name}",
            latency_ms=elapsed * 1000.0,
        )

        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        finish_reason = choice.get("finish_reason")
        usage = body.get("usage") or {}
        reas_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)

        if is_firing:
            ok, parsed, parse_err = parse_fire_json(content)
        else:
            ok, parsed, parse_err = parse_classify_json(content)

        stage_pass = bool(ok and finish_reason != "length")
        if spec.key == "deepseek" and reas_tok != 0:
            stage_pass = False
            stage_info["warning"] = f"DeepSeek emitted reasoning_tokens={reas_tok}"
        if finish_reason == "length":
            stage_info["warning"] = "finish_reason == 'length'"

        stage_info.update(
            {
                "passed": stage_pass,
                "provider_used": body.get("provider"),
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": cached_tok,
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": reas_tok,
                "billed_cost_usd": usage.get("cost"),
                "parse_ok": ok,
                "parse_error": parse_err,
                "parsed": parsed,
                "raw_preview": (content or "")[:240],
            }
        )
        checks[stage_name] = stage_info
        if not stage_pass:
            overall_ok = False

    return overall_ok, {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "passed": overall_ok,
        "checks": checks,
    }


async def probe_local_server(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    dataset: dict[str, Any],
    tracker: CostTracker,
) -> tuple[bool, dict[str, Any]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"
    info: dict[str, Any] = {"base_url": base_url, "expected_model_key": expected_model_key}
    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        info["error"] = f"Cannot reach local llama-server at {models_url}: {exc}"
        return False, info
    if m_resp.status_code != 200:
        info["error"] = f"HTTP {m_resp.status_code}: {m_resp.text[:300]}"
        return False, info

    loaded_ids = [m.get("id", "") for m in m_resp.json().get("data", [])]
    info["loaded_models"] = loaded_ids
    spec_key = expected_model_key or "qwen3-4b"
    spec = MODEL_SPECS[spec_key]
    if expected_model_key and loaded_ids:
        low = " ".join(loaded_ids).lower()
        missing = [t for t in spec.expected_local_tokens if t not in low]
        if missing:
            info["error"] = f"Loaded {loaded_ids} does not match {expected_model_key} (missing {missing})"
            return False, info

    tier_name = spec.preferred_tier_order[0]
    checks: dict[str, Any] = {}
    overall_ok = True
    for stage_name, is_firing in (("classify", False), ("fire", True)):
        messages = make_probe_messages(dataset, tier_name, is_firing=is_firing)
        payload = build_request_payload(
            spec,
            messages,
            call_seed=SEED + (1 if is_firing else 0),
            is_firing=is_firing,
            loaded_local_model=loaded_ids[0] if loaded_ids else None,
        )
        t0 = time.perf_counter()
        resp = await client.post(chat_url, json=payload)
        elapsed = time.perf_counter() - t0
        if resp.status_code != 200:
            checks[stage_name] = {"http_status": resp.status_code, "error": resp.text[:400], "passed": False}
            overall_ok = False
            continue
        body = resp.json()
        tracker.record_response(
            body,
            model=loaded_ids[0] if loaded_ids else spec.model_id,
            call_id=f"probe_local_{spec_key}_{stage_name}",
            latency_ms=elapsed * 1000.0,
            provider_override="local",
        )
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        finish_reason = choice.get("finish_reason")
        ok, parsed, parse_err = parse_fire_json(content) if is_firing else parse_classify_json(content)
        st_ok = bool(ok and finish_reason != "length")
        checks[stage_name] = {
            "passed": st_ok,
            "http_status": 200,
            "elapsed_s": round(elapsed, 2),
            "finish_reason": finish_reason,
            "parse_ok": ok,
            "parse_error": parse_err,
            "parsed": parsed,
        }
        if not st_ok:
            overall_ok = False
    info["passed"] = overall_ok
    info["checks"] = checks
    return overall_ok, info


async def main_async(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=f"probe_{args.rail}",
        results_dir=RESULTS_DIR,
        max_budget_usd=args.max_budget_usd,
        is_local=(args.rail == "local"),
        flush_every=1,
    )
    all_ok = True
    results: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if args.rail in ("cloud", "all"):
                for key in ("deepseek", "gpt6luna"):
                    print(f"[PROBE] Cloud model: {key} ({MODEL_SPECS[key].model_id}) ...")
                    ok, info = await probe_cloud_model(
                        client, MODEL_SPECS[key], dataset, tracker, args.deepseek_provider
                    )
                    results.append(info)
                    print(json.dumps(info, indent=2, ensure_ascii=False))
                    if not ok:
                        all_ok = False
            if args.rail in ("local", "all"):
                print(f"[PROBE] Local llama-server ({get_local_base_url()}) ...")
                ok, info = await probe_local_server(client, args.local_model, dataset, tracker)
                results.append(info)
                print(json.dumps(info, indent=2, ensure_ascii=False))
                if not ok:
                    all_ok = False
    except BudgetExceededError as exc:
        print(f"[BUDGET ERROR] {exc}", file=sys.stderr)
        return 2
    finally:
        summary = tracker.finalize()
        print(
            f"\n[COST] calls={summary['calls']} in={summary['prompt_tokens']} "
            f"cached={summary['cached_tokens']} out={summary['completion_tokens']} "
            f"reas={summary['reasoning_tokens']} effective_usd=${summary['effective_cost_usd']:.6f}"
        )

    print("\n=== PROBE SUMMARY ===")
    for r in results:
        lbl = r.get("model_key") or f"local({r.get('loaded_models')})"
        st = "PASS" if r.get("passed") else "FAIL"
        ch = r.get("checks") or {}
        c_ok = (ch.get("classify") or {}).get("passed", False)
        f_ok = (ch.get("fire") or {}).get("passed", False)
        prov = (ch.get("classify") or {}).get("provider_used", "local")
        reas = (ch.get("classify") or {}).get("reasoning_tokens", 0) + (ch.get("fire") or {}).get("reasoning_tokens", 0)
        print(f"  {st:4s} | {lbl:10s} | provider={prov} | classify={c_ok} | fire={f_ok} | reas_tok={reas}")
    return 0 if all_ok else 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="this study live OpenRouter & local preflight probe.")
    p.add_argument("--rail", choices=["cloud", "local", "all"], default="cloud")
    p.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default="sail")
    p.add_argument("--local-model", choices=["qwen3-4b", "llama-8b"], default=None)
    p.add_argument("--max-budget-usd", type=float, default=0.05)
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))
