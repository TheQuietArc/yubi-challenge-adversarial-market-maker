"""End-to-end reproducibility, out-of-sample generalization, and artifact verification tests."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.ablation import load_config, run_ablation
from src.evaluation.tearsheet import generate_tearsheet_html
from src.market.simulator import MarketSimulator, ScenarioConfig
from src.risk.guard import RiskConfig, RiskGuard
from src.strategy.policies import (
    AdaptiveToxicityAwareMM,
    AvellanedaStoikovMM,
    NaiveSymmetricMM,
)


def test_bit_exact_reproducibility_same_seed() -> None:
    scenario = ScenarioConfig(name="repro_test", n_steps=400)
    sim = MarketSimulator(scenario)

    for factory in (NaiveSymmetricMM, AvellanedaStoikovMM, AdaptiveToxicityAwareMM):
        t1 = sim.run(factory(), RiskGuard(RiskConfig()), seed=4242)
        t2 = sim.run(factory(), RiskGuard(RiskConfig()), seed=4242)

        assert t1.ledger.cash == t2.ledger.cash
        assert t1.ledger.realized_pnl == t2.ledger.realized_pnl
        assert t1.ledger.position_lots == t2.ledger.position_lots
        assert t1.ledger.max_drawdown == t2.ledger.max_drawdown
        assert [r.pnl for r in t1.records] == [r.pnl for r in t2.records]
        assert [r.inventory_lots for r in t1.records] == [r.inventory_lots for r in t2.records]
        assert t1.invariant_violations == []


def test_out_of_sample_generalization_and_tearsheet_export(tmp_path: Path) -> None:
    cfg = load_config("configs/default.yaml")
    # Shorten steps slightly in unit test for fast execution on unseen seeds
    for sc in cfg.scenarios:
        sc.n_steps = 600
    unseen_seeds = [777, 888, 999]

    report = run_ablation(cfg, seeds_override=unseen_seeds)
    naive = report.aggregates["NaiveSymmetricMM"]
    adaptive = report.aggregates["AdaptiveToxicityAwareMM"]

    # Zero runtime invariant violations across every episode
    assert sum(a.total_invariant_violations for a in report.aggregates.values()) == 0

    # Adaptive agent generalizes out-of-sample: lower adverse selection & better Sharpe/drawdown
    assert adaptive.mean_adverse_ticks_per_lot < naive.mean_adverse_ticks_per_lot
    assert adaptive.mean_sharpe > naive.mean_sharpe
    assert adaptive.mean_max_drawdown < naive.mean_max_drawdown

    # Self-contained HTML tear-sheet contains inline SVGs and zero external CDN links
    html_path = generate_tearsheet_html(
        report,
        output_path=tmp_path / "tearsheet.html",
        max_inventory_lots=cfg.risk.max_inventory_lots,
    )
    content = html_path.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "AdaptiveToxicityAwareMM" in content
    no_svg_ns = content.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in no_svg_ns and "https://" not in no_svg_ns


def test_competing_tight_mm_causal_tournament_no_starvation() -> None:
    cfg = load_config("configs/default.yaml")
    comp_sc = next(sc for sc in cfg.scenarios if sc.name == "competing_tight_mm")
    cfg.scenarios = [comp_sc]
    comp_sc.n_steps = 800

    report = run_ablation(cfg, seeds_override=[101, 202, 303])
    naive = report.aggregates["NaiveSymmetricMM"]
    adaptive = report.aggregates["AdaptiveToxicityAwareMM"]

    assert sum(a.total_invariant_violations for a in report.aggregates.values()) == 0
    assert adaptive.mean_pnl > naive.mean_pnl
    assert adaptive.mean_max_drawdown < naive.mean_max_drawdown
    assert adaptive.mean_fill_ratio > 0.005
