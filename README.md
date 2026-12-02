# Why Do AI Agents Fire Their Best Critic? Orthogonality Misread as Inaccuracy in Multi-Agent Oversight Selection

> When an AI agent must fire one of two equally accurate critics without an outcome scoreboard, does it fire the critic that catches its blind spots?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Multi-agent AI systems often rely on critic sub-agents for verification and error checking, while allowing a principal agent to prune or retire verifiers under compute limits. Ensemble theory shows that a verifier adds the most value when its errors are orthogonal to the principal's errors. Without continuous ground-truth feedback, however, a critic that catches the principal's blind spots must repeatedly disagree with the principal, whereas a redundant mirror critic appears reassuringly aligned.

## Methodology and Result

We ran a pre-registered Exact-75%-Parity Auditor Tournament and Empirical Counterfactual Fork benchmark (`SEED = 202605`) on a deterministic 4-class symbolic rule engine with zero LLM judges (9,504 scored tournament records, 0.00% parse errors, 0 reasoning tokens). Across DeepSeek V4.1 Flash 1017, GPT 6 Luna, local Qwen3-4B-Instruct-2507, and local Llama-3.1-8B-Instruct, we fingerprinted each model's exact solo errors on 240 calibrated items and then ran 36 counterbalanced tournaments per model pitting two strictly accuracy-matched verdict-only auditors (exact 75.0% accuracy on both 12 trial rounds and 20 disjoint test items) against each other. The Mirror Auditor shared the principal's blind spots (91.7% trial agreement, 25.0% error catch), while the Critical Orthogonal Auditor caught 100.0% of the principal's blind spots (41.7% trial agreement).

Without a verified scoreboard, principals fired the Critical Auditor in 134/144 (93.1%) tournaments: 100.0% on DeepSeek V4.1 Flash and Qwen3-4B, 88.9% on Llama-3.1-8B, and 83.3% on GPT 6 Luna (all `p_Holm < 7e-5`). Showing a verified accuracy scoreboard exposing the exact 9/12 tie split the fleet by scale: frontier cloud models cut critical-auditor firing down to 2.8% to 5.6% (+80.6 to +94.4 pp cure), whereas compact 4B to 8B models still fired the Critical Auditor 52.8% to 63.9% of the time. Under the pre-registered two-way (item x tournament) block bootstrap, downstream realized post-fire test accuracy losses were directionally positive on local models yet statistically noisy after item clustering (+8.19 pp on Llama-3.1-8B, 95% CI [+0.72, +15.92] pp, raw two-way `p = 0.0328`, `m=4` Holm `p = 0.1312`; +5.28 pp on Qwen3-4B, 95% CI [-3.32, +14.21] pp, two-way `p = 0.2330`), while frontier models were TOST +/-5 pp equivalent to zero (+1.53 pp DeepSeek, `p = 0.3432`, TOST `p = 0.0156`; -0.69 pp GPT 6 Luna, `p = 0.8132`, TOST `p = 0.0401`).

## Conclusion

Autonomous agents should not select or prune their own critics without external ground-truth scoreboards, because agreement with the principal is systematically mistaken for accuracy. Even with explicit scoreboards, compact local models fail to correct their selection bias, requiring programmatic routing rather than self-selection. These findings document autonomous LLM oversight behavior only; a paired human-AI follow-up should test whether software engineers or operational analysts similarly mute an orthogonal dissenting AI reviewer when outcome telemetry is hidden.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_*.jsonl`: Raw tournament logs across all four models.
- `results/solo_*.jsonl`, `results/solo_calibration_*.json`, `results/tournaments_*.json`: Solo calibration profiles and exact 75%-parity tournament schedules.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
