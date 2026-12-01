from __future__ import annotations

import hashlib
import io
import sys
import uuid
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from qrw.analytics.overfitting import estimate_brain_dsr
from qrw.brain.ai_assistant import (
    DeterministicOpenMomLLM,
    LLMProvider,
    OpenAICompatibleLLM,
    mask_secret,
    propose_with_report,
)
from qrw.brain.catalog_sync import import_catalog_json, seed_starter_catalog
from qrw.brain.client_adapter import (
    BrainSimConfig,
    BrainSimRunner,
    DryRunBrainRunner,
    OptionalLiveBrainRunner,
    RateLimitedBrainRunner,
)
from qrw.brain.fastexpr.validator import FastExprValidator
from qrw.domain.models import Hypothesis
from qrw.mt5.loader import OHLCVSeries, load_mt5_csv
from qrw.mt5.strategies.open_momentum import OpenMomentumConfig
from qrw.mt5.walk_forward import run_open_momentum_walk_forward
from qrw.storage.duckdb_store import DuckDBStore


def _configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _safe_text(text: str) -> str:
    for ch in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(ch, "-")
    return text


_configure_console_utf8()
app = typer.Typer(help="Quant Research Workbench CLI")

DbPathOpt = Annotated[Path, typer.Option("--db", help="DuckDB database path")]


def _make_demo_m15_bars(n_days: int = 120) -> OHLCVSeries:
    rng = np.random.default_rng(7)
    bars_per_day = 26
    n = n_days * bars_per_day
    start = np.datetime64("2025-01-02T09:30")
    ts_list: list[np.datetime64] = []
    for d in range(n_days):
        day_start = start + np.timedelta64(d, "D")
        for b in range(bars_per_day):
            ts_list.append(day_start + np.timedelta64(b * 15, "m"))

    returns = rng.normal(0.0, 0.0012, size=n)
    for d in range(n_days):
        base = d * bars_per_day
        impulse = rng.choice([-1.0, 1.0]) * 0.0022
        returns[base] += impulse
        returns[base + 1] += 0.6 * impulse
        returns[base + 2] += 0.5 * impulse
        returns[base + 3] += 0.4 * impulse

    close = 20000.0 * np.cumprod(1.0 + returns)
    open_p = np.concatenate(([20000.0], close[:-1]))
    spread = np.abs(rng.normal(8.0, 3.0, size=n))
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    vol = rng.uniform(100.0, 1000.0, size=n)
    return OHLCVSeries(
        timestamps=np.array(ts_list, dtype="datetime64[m]"),
        open=open_p,
        high=high,
        low=low,
        close=close,
        volume=vol,
    )


@app.command("init-db")
def init_db(db_path: DbPathOpt = Path("data/local/qrw.duckdb")) -> None:
    """Initialize DuckDB experiment store schema."""
    DuckDBStore(db_path).init_schema()
    typer.echo(f"DuckDB initialized at {db_path}")


@app.command("lint")
def lint(expression: str) -> None:
    """Parse, validate, and canonicalize a FASTEXPR expression."""
    report = FastExprValidator().validate(expression)
    typer.echo(f"valid={report.is_valid} depth={report.depth} params={report.param_count}")
    if report.canonical_expr:
        typer.echo(f"canonical={report.canonical_expr}")
        typer.echo(f"hash={report.canonical_hash}")
    if report.fields_used:
        typer.echo(f"fields={', '.join(report.fields_used)}")
    for w in report.warnings:
        typer.echo(f"WARNING: {w}")
    for err in report.errors:
        typer.echo(f"ERROR: {err}", err=True)
    if not report.is_valid:
        raise typer.Exit(code=1)


@app.command("mt5-backtest")
def mt5_backtest(
    csv_path: Annotated[Path | None, typer.Option("--csv", help="Path to MT5 OHLC CSV")] = None,
    demo: Annotated[bool, typer.Option("--demo", help="Run on synthetic M15 benchmark")] = False,
    symbol: Annotated[str, typer.Option("--symbol")] = "NDX_M15",
    family: Annotated[str, typer.Option("--family")] = "open_momentum_intraday",
    open_hour: Annotated[int, typer.Option("--open-hour")] = 9,
    open_minute: Annotated[int, typer.Option("--open-minute")] = 30,
    cost_bps: Annotated[float, typer.Option("--cost-bps")] = 1.0,
    folds: Annotated[int, typer.Option("--folds")] = 4,
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Run Walk-Forward Open Momentum backtest with DSR and log to DuckDB."""
    if not demo and csv_path is None:
        typer.echo("ERROR: Provide --csv <path> or --demo", err=True)
        raise typer.Exit(code=1)

    bars = _make_demo_m15_bars() if demo else load_mt5_csv(csv_path)  # type: ignore[arg-type]
    grid = [
        OpenMomentumConfig(
            open_hour=open_hour,
            open_minute=open_minute,
            orb_bars=orb,
            hold_bars=hold,
            min_impulse_atr=imp,
        )
        for orb in (1, 2)
        for hold in (2, 4, 6)
        for imp in (0.15, 0.35)
    ]

    store = DuckDBStore(db_path)
    store.init_schema()
    prior_trials = store.count_family_trials(family)

    wf = run_open_momentum_walk_forward(
        bars=bars,
        symbol=symbol,
        param_grid=grid,
        n_folds=folds,
        cost_bps=cost_bps,
        prior_family_trials=prior_trials,
    )

    hyp_id = f"hyp_{family}"
    store.upsert_hypothesis(
        Hypothesis(
            hypothesis_id=hyp_id,
            domain="mt5_timeseries",
            family_name=family,
            rationale="Opening session impulse persists over short intraday holding horizons.",
        )
    )
    expr_desc = (
        f"open_mom_wf(symbol={symbol}, open={open_hour:02d}:{open_minute:02d}, bps={cost_bps})"
    )
    cand_hash = hashlib.sha256(expr_desc.encode("utf-8")).hexdigest()
    cand_id = f"cand_{cand_hash[:12]}"
    store.upsert_candidate(
        candidate_id=cand_id,
        hypothesis_id=hyp_id,
        raw_expression=expr_desc,
        canonical_ast_hash=cand_hash,
        ast_depth=1,
        param_count=len(grid),
        source="human",
    )
    status = "passed_triage" if wf.overfitting.is_significant_95 else "rejected"
    store.record_run(
        run_id=f"run_{uuid.uuid4().hex[:12]}",
        candidate_id=cand_id,
        engine="mt5_walkforward",
        universe_or_symbol=symbol,
        sharpe=wf.oos_metrics.sharpe_annual,
        turnover=wf.oos_metrics.turnover,
        returns_ann=wf.oos_metrics.annualized_return,
        max_drawdown=wf.oos_metrics.max_drawdown,
        trial_count_at_run=wf.overfitting.trial_count,
        deflated_sharpe_prob=wf.overfitting.deflated_sharpe_prob,
        status=status,
        raw_payload={"folds": len(wf.folds), "grid_size": len(grid)},
    )

    typer.echo(f"=== MT5 WALK-FORWARD REPORT ({symbol}) ===")
    for f in wf.folds:
        typer.echo(
            f"Fold {f.fold_index}: IS_SR={f.is_sharpe_annual:.2f} | "
            f"OOS_SR={f.oos_sharpe_annual:.2f} | orb={f.selected_config.orb_bars} "
            f"hold={f.selected_config.hold_bars} imp={f.selected_config.min_impulse_atr}"
        )
    typer.echo(
        f"OOS_Sharpe={wf.oos_metrics.sharpe_annual:.2f} | "
        f"AnnRet={wf.oos_metrics.annualized_return:.2%} | "
        f"MaxDD={wf.oos_metrics.max_drawdown:.2%} | "
        f"Turnover={wf.oos_metrics.turnover:.3f}"
    )
    typer.echo(
        f"Trials={wf.overfitting.trial_count} | "
        f"DSR_Prob={wf.overfitting.deflated_sharpe_prob:.3f} | "
        f"Status={status}"
    )


@app.command("brain-seed-catalog")
def brain_seed_catalog(
    json_path: Annotated[Path | None, typer.Option("--json", help="Optional BRAIN JSON")] = None,
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Seed or import BRAIN field metadata into DuckDB."""
    store = DuckDBStore(db_path)
    store.init_schema()
    n = seed_starter_catalog(store) if json_path is None else import_catalog_json(store, json_path)
    typer.echo(f"Catalog synced: {n} fields stored in {db_path}")


@app.command("brain-propose")
def brain_propose(
    family: Annotated[str, typer.Option("--family")] = "brain_open_momentum",
    rationale: Annotated[
        str, typer.Option("--rationale")
    ] = "Cross-sectional open-to-close impulse normalized by intraday range and sector.",
    use_llm: Annotated[bool, typer.Option("--llm", help="Use QRW_LLM_API_KEY provider")] = False,
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Generate, AST-validate, and deduplicate BRAIN FASTEXPR candidates."""
    store = DuckDBStore(db_path)
    store.init_schema()
    if not store.list_novel_fields(min_coverage=0.0, max_alpha_count=999999):
        seed_starter_catalog(store)

    llm: LLMProvider = OpenAICompatibleLLM() if use_llm else DeterministicOpenMomLLM()
    hyp = Hypothesis(
        hypothesis_id=f"hyp_{family}",
        domain="brain_cross_sectional",
        family_name=family,
        rationale=rationale,
    )
    rep = propose_with_report(store, llm, hyp)
    typer.echo(
        f"Accepted={len(rep.accepted)} | Rejected_or_Dup={len(rep.rejected_notes)} | "
        f"Attempts={rep.attempts} | Latency={rep.latency_ms:.0f}ms"
    )
    for c in rep.accepted:
        typer.echo(f"  + [{c.candidate_id}] {c.raw_expression}")
        typer.echo(f"    rationale: {_safe_text(c.economic_intuition)}")
    for note in rep.rejected_notes:
        typer.echo(f"  - {_safe_text(note)}")


@app.command("report")
def report(
    limit: Annotated[int, typer.Option("--limit")] = 15,
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Print recent experiment runs stored in DuckDB."""
    store = DuckDBStore(db_path)
    store.init_schema()
    rows = store.summary_runs(limit=limit)
    if not rows:
        typer.echo("No experiment runs recorded yet.")
        return
    for fam, eng, expr, sr, dsr, st in rows:
        typer.echo(f"[{st}] {fam} ({eng}) SR={sr:.2f} DSR={dsr:.3f} | {expr}")


@app.command("brain-simulate")
def brain_simulate(
    limit: Annotated[int, typer.Option("--limit")] = 5,
    live: Annotated[bool, typer.Option("--live", help="Use live BRAIN session adapter")] = False,
    region: Annotated[str, typer.Option("--region")] = "USA",
    universe: Annotated[str, typer.Option("--universe")] = "TOP3000",
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Run queued BRAIN candidates through rate-limited runner and compute DSR."""
    store = DuckDBStore(db_path)
    store.init_schema()
    pending = store.get_pending_candidates(domain="brain_cross_sectional", limit=limit)
    if not pending:
        typer.echo("No pending BRAIN candidates. Run 'qrw brain-propose' first.")
        return
    inner: BrainSimRunner = OptionalLiveBrainRunner() if live else DryRunBrainRunner()
    jitter = (3.0, 7.0) if live else (0.0, 0.0)
    runner = RateLimitedBrainRunner(
        inner, max_batch_size=15, min_jitter_s=jitter[0], max_jitter_s=jitter[1]
    )
    results = runner.simulate_batch(
        [p[2] for p in pending], BrainSimConfig(region=region, universe=universe)
    )
    for (cid, family, _expr), res in zip(pending, results, strict=True):
        trials = store.count_family_trials(family) + 1
        dsr = estimate_brain_dsr(res.sharpe, trial_count=trials)
        passed = res.sharpe >= 1.25 and res.fitness >= 1.0 and dsr.deflated_sharpe_prob >= 0.90
        status = "ready_for_manual_submit" if passed else "rejected"
        store.record_run(
            run_id=f"run_{uuid.uuid4().hex[:12]}",
            candidate_id=cid,
            engine="brain_live" if live else "brain_dry_run",
            universe_or_symbol=f"{region}_{universe}",
            sharpe=res.sharpe,
            fitness=res.fitness,
            turnover=res.turnover,
            returns_ann=res.returns_ann,
            max_drawdown=res.max_drawdown,
            self_corr=res.self_corr,
            trial_count_at_run=trials,
            deflated_sharpe_prob=dsr.deflated_sharpe_prob,
            status=status,
            raw_payload={"status": res.status},
        )
        typer.echo(
            f"[{status}] {cid} SR={res.sharpe:.2f} "
            f"Fit={res.fitness:.2f} DSR={dsr.deflated_sharpe_prob:.3f}"
        )


@app.command("llm-check")
def llm_check() -> None:
    """Verify .env LLM configuration and structured JSON connectivity."""
    import json
    import time

    llm = OpenAICompatibleLLM()
    typer.echo(f"Base URL : {llm.base_url}")
    typer.echo(f"Model    : {llm.model}")
    typer.echo(f"API Key  : {mask_secret(llm.api_key)}")
    if not llm.api_key:
        typer.echo("ERROR: Copy .env.example to .env and set QRW_LLM_API_KEY.", err=True)
        raise typer.Exit(code=1)
    t0 = time.perf_counter()
    raw = llm.complete_json(
        "Return strict JSON only.",
        'Return exactly {"status": "ok", "ready": true}',
    )
    ms = (time.perf_counter() - t0) * 1000.0
    parsed = json.loads(raw)
    typer.echo(f"LLM OK ({ms:.0f}ms): {parsed}")


@app.command("brain-check")
def brain_check() -> None:
    """Verify WorldQuant BRAIN session cookie without running simulations."""
    client = OptionalLiveBrainRunner()
    if not client.cookie:
        typer.echo("ERROR: QRW_BRAIN_COOKIE is not set in .env.", err=True)
        raise typer.Exit(code=1)
    auth = client.check_auth()
    user_info = auth.get("user", {})
    uid = user_info.get("id", "unknown") if isinstance(user_info, dict) else "unknown"
    typer.echo(f"BRAIN Session OK -> user_id={uid}")


@app.command("brain-log")
def brain_log(
    expr: Annotated[str, typer.Option("--expr")],
    family: Annotated[str, typer.Option("--family")],
    sharpe: Annotated[float, typer.Option("--sharpe")],
    fitness: Annotated[float, typer.Option("--fitness")],
    turnover: Annotated[float, typer.Option("--turnover")],
    returns: Annotated[float, typer.Option("--returns")] = 0.0,
    drawdown: Annotated[float, typer.Option("--drawdown")] = 0.0,
    status: Annotated[str, typer.Option("--status")] = "needs_improvement",
    db_path: DbPathOpt = Path("data/local/qrw.duckdb"),
) -> None:
    """Log an actual WorldQuant BRAIN simulation result into DuckDB for AI feedback."""
    from qrw.analytics.overfitting import estimate_brain_dsr

    store = DuckDBStore(db_path)
    store.init_schema()
    rep = FastExprValidator().validate(expr)
    h_id = f"hyp_{family}"
    store.upsert_hypothesis(
        Hypothesis(
            hypothesis_id=h_id,
            domain="brain_cross_sectional",
            family_name=family,
            rationale=f"Empirical BRAIN web UI evaluation ({family}).",
        )
    )
    c_hash = rep.canonical_hash or hashlib.sha256(expr.encode("utf-8")).hexdigest()
    existing_id = store.get_candidate_id_by_hash(c_hash)
    c_id = existing_id or f"cand_{c_hash[:10]}"
    if existing_id is None:
        store.upsert_candidate(
            candidate_id=c_id,
            hypothesis_id=h_id,
            raw_expression=expr,
            canonical_ast_hash=c_hash,
            ast_depth=rep.depth or 1,
            param_count=rep.param_count or 1,
            source="human_brain_ui",
        )
    trials = store.count_family_trials(family) + 1
    dsr = estimate_brain_dsr(sharpe, trial_count=trials)
    store.record_run(
        run_id=f"run_{uuid.uuid4().hex[:12]}",
        candidate_id=c_id,
        engine="brain_real_ui",
        universe_or_symbol="USA_TOP3000_D1",
        sharpe=sharpe,
        fitness=fitness,
        turnover=turnover,
        returns_ann=returns,
        max_drawdown=drawdown,
        trial_count_at_run=trials,
        deflated_sharpe_prob=dsr.deflated_sharpe_prob,
        status=status,
        raw_payload={"source": "manual_web_ui"},
    )
    typer.echo(f"Logged real BRAIN result [{status}] SR={sharpe:.2f} Fit={fitness:.2f}")


@app.command("info")
def info() -> None:
    """Show workbench status."""
    typer.echo("quant-research-workbench v0.1.0 ready")


if __name__ == "__main__":
    app()
