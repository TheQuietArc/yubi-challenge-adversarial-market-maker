# Adversarial Market-Making Agent (Yubi Engineering Challenge — Problem 3)

Production-grade, deterministic, event-driven Limit Order Book (LOB) simulator and toxicity-aware adaptive market-making engine built in Python 3.11+ with exact integer tick/lot & `Decimal` accounting, `O(1)` incremental microstructure features, an online NumPy toxicity classifier, and an unbypassable `RiskGuard` firewall.

## System Architecture

```mermaid
flowchart LR
    SIM["MarketSimulator & Adversarial Counterparties<br/>(Noise, Sweeper, Sniper, Spoofer, VolShock)"] -->|BookSnapshot + Fills| FE["MicrostructureFeatureEngine<br/>O(1) Microprice, EWMA Vol, OFI, VPIN"]
    FE -->|MicrostructureFeatures| STRAT["Strategy Policy<br/>(Naive / Avellaneda-Stoikov / AdaptiveToxicityAwareMM)"]
    STRAT -->|DesiredQuote + p_toxic| GUARD["RiskGuard Firewall<br/>(NaN/Inf, Inventory, Drawdown, Crossed-Quote, Rate)"]
    GUARD -->|AgentAction| LOB["LimitOrderBook<br/>O(1) FIFO Price-Time + Exact Decimal PnLLedger"]
    LOB -->|StepRecord Telemetry| EVAL["Ablation Runner & Static HTML Tear-Sheet<br/>(artifacts/tearsheet.html)"]
```

```text
+--------------------+     BookSnapshot      +-------------------------+
|  LimitOrderBook    | --------------------> | MicrostructureFeatures  |
|  (O(1) FIFO dict   |                       | (Microprice, EWMA Vol,  |
|   + lazy heaps)    | <---- AgentAction --- |  OFI, O(1) VPIN)        |
+--------------------+          |            +------------+------------+
         ^                      |                         |
         | Adversarial Flow     |                         v
+--------+-----------+    +-----+------+      +-----------+------------+
| Counterparties:    |    | RiskGuard  | <--- | AdaptiveToxicityAwareMM|
| - NoiseTrader      |    | (Hard Caps,|      | (AS + Online Logistic  |
| - InformedSweeper  |    |  Kill-Sw,  |      |  + Asymmetric Skew +   |
| - LatencySniper    |    |  Uncross)  |      |  Safe Cooldown)        |
| - QuoteSpoofer     |    +------------+      +------------------------+
| - VolShockRegime   |
+--------------------+
```

## Quick Start (Single-Command Run)

```bash
# 1. Create virtual environment and install exact pinned dependencies
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.lock

# 2. Run unit + Hypothesis property-based tests
make test

# 3. Run full 5-scenario x 5-seed out-of-sample ablation & generate artifacts/tearsheet.html
make run
```

### Additional Commands

- `make benchmark` — Extended 10-seed out-of-sample stress benchmark (`150` episodes).
- `make lint` — Run `ruff` static checks across `src/` and `tests/`.
- `make docker-run` — Build `Dockerfile` (`python:3.11-slim`, pinned `requirements.lock`) and run offline (`--network none`) mounting `./artifacts`.

## Repository Layout

- `configs/default.yaml` — Modular market, risk firewall, feature, strategy, and 5-scenario definitions.
- `src/domain/` — Integer tick/lot `Order`, `Fill`, `BookSnapshot`, `DesiredQuote`, `AgentAction`, and exact `Decimal` FIFO `PnLLedger`.
- `src/market/` — `O(1)`-amortized FIFO `LimitOrderBook`, pluggable adversarial counterparties, and deterministic `MarketSimulator`.
- `src/features/` — `O(1)` incremental microprice, EWMA volatility, Cont-Kukanov-Stoikov OFI, and ring-buffered VPIN.
- `src/strategy/` — `NaiveSymmetricMM`, `AvellanedaStoikovMM`, and `AdaptiveToxicityAwareMM` (online NumPy logistic + Bayesian hazard estimator).
- `src/risk/` — Decoupled `RiskGuard` firewall enforcing inventory caps, drawdown kill-switch, uncrossed quotes, and rate limits.
- `src/evaluation/` — Metrics engine, ablation runner, and self-contained inline-SVG HTML tear-sheet generator (`artifacts/tearsheet.html`).
- `tests/` — Deterministic LOB invariants, Hypothesis property-based risk fuzzing, strategy edge cases, and end-to-end reproducibility tests.
