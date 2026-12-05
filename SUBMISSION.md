# Problem 3 – Adversarial Market-Making Agent

- **Candidate Name:** `Ashutosh Gupta`
- **Institution & Roll Identifier:** `Vellore Institute of Technology | 23BCE10622`
- **GitHub Repository Link:** `https://github.com/TheQuietArc/yubi-challenge-adversarial-market-maker`
- **Target Commit Hash:** `4106ae23aeed9f3e012104c3062c6a4fdfc67c80` (code freeze; tagged `v1.0-submission`)

## 1. Problem Definition

Market makers earn bid-ask spreads by providing continuous liquidity, yet suffer **adverse selection** from informed sweepers, latency snipers picking off stale quotes, spoofers distorting imbalance, and volatility droughts. Classical quoters underprice toxic flow and accumulate adverse inventory. We build a deterministic Limit Order Book (LOB) and a toxicity-aware market maker guarded by an unbypassable risk firewall.

## 2. Solution Approach with Usecase

Liquidity providers must adapt to shocks without lookahead or offline retraining:
- **User Flow:** (1) Set risk/policy/scenario parameters in `configs/default.yaml`; (2) Run `make run` or `make docker-run`; (3) Inspect ablation tables and `artifacts/tearsheet.html`.
- **Trade-Off & Rationale:** We pair **Avellaneda-Stoikov** with an online NumPy logistic/Bayesian toxicity estimator (`AdaptiveToxicityAwareMM`) over deep RL—trading offline capacity for `O(1)` updates, zero bloat, and explainability behind `RiskGuard`.

## 3. User Interface Design

The CLI (`make run`) executes multi-scenario ablation benchmarks, prints summary tables, verifies zero invariant violations, and exports a **self-contained static HTML tear-sheet** (`artifacts/tearsheet.html`, zero external CDN/JS). Inline SVGs plot cumulative PnL, inventory versus `RiskGuard` caps, spread versus online `p_toxic`, and invariant badges.

## 4. System Architecture & Technical Approach

All prices, lots, and cash use integer tick/lot arithmetic and exact `Decimal` FIFO lot matching (`PnLLedger`) for zero float drift.

- **LOB Engine (`LimitOrderBook`):** Price levels use insertion-ordered `dict[int, Order]` (`O(1)` FIFO enqueue, pop, and cancel) with lazy min/max heaps for `O(1)` amortized BBO lookup.
- **O(1) Features (`MicrostructureFeatureEngine`):** Tracks capped-depth microprice, fast/slow EWMA volatility, Cont-Kukanov-Stoikov OFI, executed trade imbalance, and a fixed-capacity ring buffer with running sum for `O(1)` VPIN.
- **Online Toxicity ML (`AdaptiveToxicityAwareMM`):** An 8-feature pure-NumPy L2-regularized logistic SGD classifier blended with a Bayesian hazard prior outputs `p_toxic` in `[0, 1]`. Causal markout labels (`1.0` if loss `>= 1.5` ticks after `3` steps, `0.0` if `<= 0.25`) update weights strictly post-horizon. Effective arrival intensity `kappa` scales smoothly with `exp(-(sigma/vol_ref)^2) * (1 - p_toxic)^2` above an `edge_vol_coeff * sigma` floor using `round()` tick calibration, tightening competitively in calm benign flow while widening asymmetrically under toxicity/spoofing.

## 5. Invariants, Concurrency & Edge Conditions

`RiskGuard` enforces hard safety invariants between `Strategy` and `LimitOrderBook`:

- **Conservation & Accounting:** Multi-agent tests verify zero double-fills, strict price-time priority, share conservation (`sum(pos) == 0`), cash conservation (`sum(delta_cash) == 0`), and exact `realized + unrealized == total_pnl`.
- **Risk Firewall (250 Hypothesis-fuzzed cases):** Rejects `NaN`/`inf`/bool/invalid quotes; bounds `bid_sz <= min(max_order, max_inv - pos)` and `ask_sz <= min(max_order, max_inv + pos)`; enforces `ask_px - bid_px >= 1`; rate-limits per-step orders; and latches a permanent drawdown kill-switch.
- **Edge Cases:** Verified against empty/one-sided books, flash crashes, stale feeds, and toxic sweeps. Single-threaded deterministic event loop; multi-writer deployments require a single-writer sequencer before `LimitOrderBook`/`RiskGuard`.

## 6. Empirical Benchmarks & Performance Metrics

Evaluated via `make run` (macOS arm64, Python 3.11.17) across **6 scenarios x 5 unseen seeds (`101..505`, 90 episodes, 180,000 steps; 10.18s)** including `competing_tight_mm` (causal `±1..±2` competitor):

| Strategy | Mean PnL ($) | Sharpe | Sortino | Max DD ($) | AdvSel (t/l) | Fill % | Lat p50/p95/p99 (us) | Viol |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NaiveSymmetricMM | -90.60 | -0.48 | -0.61 | 138.09 | 3.476 | 18.92% | 7.5/9.2/33.1 | 0 |
| AvellanedaStoikovMM | -93.11 | -0.48 | -0.63 | 146.46 | 2.174 | 18.75% | 13.2/16.6/46.2 | 0 |
| AdaptiveToxicityAwareMM | **+62.96** | **0.62** | **0.89** | **64.96** | **0.779** | 13.55% | 21.5/48.5/209.5 | **0** |

`AdaptiveToxicityAwareMM` earns positive mean PnL across 5/6 scenarios (and `-$0.70` vs `-$32.32` Naive / `-$64.50` AS in `competing_tight_mm`), halves Max Drawdown (`$64.96` vs `$138.09`), and slashes adverse selection (`0.779` vs `3.476` t/l) with zero violations.

## 7. Trade-Off Analysis & Scalability Limits

The pure-Python tick loop achieves 21.5 us median decision latency (~17,680 steps/sec end-to-end). At 10x–100x live throughput (>200k msgs/sec), Python object allocation (`BookSnapshot`, `Order`, `Decimal`) and GC pauses dominate. Remediation: port the LOB, integer tick ledger, and ring-buffered SGD core to Rust (`PyO3`) or Cython over lock-free SPSC ring buffers while keeping `RiskGuard` inline pre-wire.

## 8. AI Assistance Audit Log

- **Tools Used:** Antigravity AI coding assistant (`Gemini` LLM engine) with `Python 3.11`, `pytest`, `hypothesis`, and `ruff`.
- **Real Bug Discovered & Fixed:** Hypothesis fuzzing in `tests/test_risk_invariants.py` exposed a bug in `RiskGuard._sanitize_int`: on `ask_sz = -1000000001.0`, the `1_000_000_000` overflow guard returned `-1_000_000_000` before `allow_zero` negative clamping, leaking a negative lot size. Moving negative clamping after the overflow check resolved all 250 fuzzed cases.
