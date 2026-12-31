"""Closed-trade analytics and bootstrap Monte Carlo simulation."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import zlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

_IST = timezone(timedelta(hours=5, minutes=30))
_SESSION_OPEN_MINUTES = 9 * 60 + 15
_SESSION_CLOSE_MINUTES = 15 * 60 + 30
_SESSION_WINDOW_MINUTES = 30
_MIN_WINDOW_SESSIONS = 8


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _date(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        result = datetime.fromisoformat(text)
        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)
        return result.astimezone(_IST)
    except ValueError:
        return None


def _session_window(opened: datetime | None) -> str | None:
    if opened is None:
        return None
    minute = opened.hour * 60 + opened.minute
    if minute < _SESSION_OPEN_MINUTES or minute >= _SESSION_CLOSE_MINUTES:
        return None
    start = _SESSION_OPEN_MINUTES + ((minute - _SESSION_OPEN_MINUTES) // _SESSION_WINDOW_MINUTES) * _SESSION_WINDOW_MINUTES
    end = min(start + _SESSION_WINDOW_MINUTES, _SESSION_CLOSE_MINUTES)
    return f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"


def _session_windows() -> list[str]:
    windows = []
    start = _SESSION_OPEN_MINUTES
    while start < _SESSION_CLOSE_MINUTES:
        end = min(start + _SESSION_WINDOW_MINUTES, _SESSION_CLOSE_MINUTES)
        windows.append(f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}")
        start = end
    return windows


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile / 100
    lower = math.floor(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _normalize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        key = str(row.get("spread_group_id") or row.get("id") or f"row_{index}")
        grouped[key].append(row)

    trades = []
    for key, legs in grouped.items():
        first = legs[0]
        is_spread = bool(first.get("spread_group_id"))
        pnl = sum(_number(leg.get("realized_pnl")) for leg in legs)
        open_dates = [d for d in (_date(leg.get("opened_at")) for leg in legs) if d]
        close_dates = [d for d in (_date(leg.get("closed_at")) for leg in legs) if d]
        opened = min(open_dates) if open_dates else None
        closed = max(close_dates) if close_dates else opened
        risk = max(0.0, _number(first.get("max_loss_cap"))) if is_spread else 0.0
        entry = _number(first.get("entry_price"))
        stop = _number(first.get("stop_loss_price"))
        quantity = max(1.0, _number(first.get("quantity"), 65.0))
        if not is_spread and entry > 0:
            risk = (entry - stop) * quantity if 0 < stop < entry else entry * quantity * 0.25
        strategy = str(first.get("spread_type") or "").upper()
        if not strategy:
            context = first.get("entry_context_json")
            try:
                context = json.loads(context) if isinstance(context, str) else context
                strategy = str((context or {}).get("strategy_mode") or (context or {}).get("signal_kind") or "UNKNOWN").upper()
            except (TypeError, ValueError):
                strategy = "UNKNOWN"
        r_multiple = pnl / risk if risk > 1 else None
        trades.append({
            "key": key,
            "symbol": str(first.get("symbol") or "^NSEI"),
            "side": "SPREAD" if is_spread else str(first.get("option_type") or "CE").upper(),
            "strategy": strategy,
            "pnl": round(pnl, 2),
            "fees": round(sum(_number(leg.get("fees")) for leg in legs), 2),
            "risk_rs": round(risk, 2),
            "r_mult": round(r_multiple, 4) if r_multiple is not None else None,
            "hold_min": max(0.0, (closed - opened).total_seconds() / 60) if opened and closed else 0.0,
            "mfe_pct": max((_number(leg.get("mfe_pct")) for leg in legs), default=0.0),
            "mae_pct": min((_number(leg.get("mae_pct")) for leg in legs), default=0.0),
            "exit_event": str(first.get("exit_event") or first.get("exit_reason") or "CLOSED"),
            "weekday": opened.strftime("%a") if opened else "?",
            "hour_ist": f"{opened.hour:02d}:00" if opened else "?",
            "session_date": opened.date().isoformat() if opened else None,
            "session_window": _session_window(opened),
            "closed_at": closed.isoformat() if closed else "",
        })
    return sorted(trades, key=lambda trade: trade["closed_at"])


def _breakdown(trades: Sequence[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        groups[str(trade[field])].append(trade)
    result = []
    for label, group in groups.items():
        pnls = [trade["pnl"] for trade in group]
        rs = [trade["r_mult"] for trade in group if trade["r_mult"] is not None]
        wins = sum(pnl > 0 for pnl in pnls)
        net = sum(pnls)
        result.append({
            "label": label,
            "trades": len(group),
            "win_rate_pct": round(wins * 100 / len(group), 1),
            "net_pnl": round(net, 2),
            "expectancy_rs": round(net / len(group), 2),
            "avg_r": round(statistics.fmean(rs), 3) if rs else 0.0,
        })
    return sorted(result, key=lambda item: item["net_pnl"], reverse=True)


def _log_strategy_posterior(mean_r: float, log_scale: float, observations: Sequence[float]) -> float:
    if not math.isfinite(mean_r) or not -8 < log_scale < 6:
        return -math.inf
    scale = math.exp(log_scale)
    degrees_of_freedom = 4.0
    likelihood = -len(observations) * log_scale
    likelihood -= sum(
        (degrees_of_freedom + 1) / 2
        * math.log1p(((value - mean_r) / scale) ** 2 / degrees_of_freedom)
        for value in observations
    )
    mean_prior = -0.5 * (mean_r / 2.0) ** 2
    scale_prior = -0.5 * (log_scale / 0.8) ** 2
    return likelihood + mean_prior + scale_prior


def _sample_strategy_posterior(observations: Sequence[float], seed: int) -> tuple[list[float], float]:
    draws = 1600
    warmup = 800
    rng = random.Random(seed)
    mean_r = statistics.fmean(observations)
    log_scale = math.log(max(0.25, statistics.pstdev(observations) if len(observations) > 1 else 1.0))
    log_prob = _log_strategy_posterior(mean_r, log_scale, observations)
    mean_step = 0.2
    scale_step = 0.12
    accepted = 0
    batch_accepted = 0
    kept = []

    for iteration in range(warmup + draws):
        proposed_mean = mean_r + rng.gauss(0, mean_step)
        proposed_log_scale = log_scale + rng.gauss(0, scale_step)
        proposed_log_prob = _log_strategy_posterior(proposed_mean, proposed_log_scale, observations)
        if math.log(max(rng.random(), 1e-300)) < proposed_log_prob - log_prob:
            mean_r, log_scale, log_prob = proposed_mean, proposed_log_scale, proposed_log_prob
            accepted += 1
            batch_accepted += 1
        if iteration < warmup and (iteration + 1) % 100 == 0:
            adjustment = math.exp(max(-0.2, min(0.2, batch_accepted / 100 - 0.3)))
            mean_step = min(0.8, max(0.03, mean_step * adjustment))
            scale_step = min(0.6, max(0.02, scale_step * adjustment))
            batch_accepted = 0
        if iteration >= warmup:
            kept.append(mean_r)
    return kept, accepted / (warmup + draws)


def _rhat(chains: Sequence[Sequence[float]]) -> float:
    length = min((len(chain) for chain in chains), default=0)
    if len(chains) < 2 or length < 2:
        return 1.0
    means = [statistics.fmean(chain[:length]) for chain in chains]
    variances = [statistics.variance(chain[:length]) for chain in chains]
    within = statistics.fmean(variances)
    if within <= 1e-12:
        return 1.0
    between = length * statistics.variance(means)
    estimate = ((length - 1) / length) * within + between / length
    return math.sqrt(max(0.0, estimate / within))


def _posterior_summary(strategy: str, window: str, trade_count: int, observations: Sequence[float]) -> dict[str, Any]:
    seed = zlib.crc32(f"{strategy}|{window}".encode("utf-8"))
    chains = [
        _sample_strategy_posterior(observations, seed + chain_index * 104729)
        for chain_index in range(2)
    ]
    samples = chains[0][0] + chains[1][0]
    return {
        "strategy": strategy,
        "window": window,
        "trades": trade_count,
        "sessions": len(observations),
        "posterior_mean_r": round(statistics.fmean(samples), 3),
        "credible_interval_r": [
            round(_percentile(samples, 5), 3),
            round(_percentile(samples, 95), 3),
        ],
        "prob_positive_pct": round(sum(value > 0 for value in samples) * 100 / len(samples), 1),
        "rhat": round(_rhat([chain[0] for chain in chains]), 3),
        "acceptance_rate_pct": round(statistics.fmean(chain[1] for chain in chains) * 100, 1),
        "_samples": samples,
    }


def _mark_probability_best(candidates: list[dict[str, Any]]) -> None:
    if len(candidates) < 2:
        return
    draw_count = min(len(candidate["_samples"]) for candidate in candidates)
    wins = [0.0] * len(candidates)
    for index in range(draw_count):
        best = max(candidate["_samples"][index] for candidate in candidates)
        winners = [i for i, candidate in enumerate(candidates) if candidate["_samples"][index] == best]
        for winner in winners:
            wins[winner] += 1 / len(winners)
    for candidate, win_count in zip(candidates, wins):
        candidate["prob_best_pct"] = round(win_count * 100 / draw_count, 1)


def _public_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in candidate.items() if not key.startswith("_")}


def analyze_strategy_windows(trades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    daily_returns: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    trade_counts: dict[tuple[str, str], int] = defaultdict(int)
    for trade in trades:
        window = trade.get("session_window")
        session_date = trade.get("session_date")
        r_multiple = trade.get("r_mult")
        if not window or not session_date or r_multiple is None:
            continue
        strategy = str(trade.get("strategy") or "UNKNOWN")
        daily_returns[(window, strategy, session_date)].append(_number(r_multiple))
        trade_counts[(window, strategy)] += 1

    window_rows = []
    all_candidates = []
    for window in _session_windows():
        by_strategy: dict[str, list[float]] = defaultdict(list)
        for (trade_window, strategy, _session_date), values in daily_returns.items():
            if trade_window == window:
                by_strategy[strategy].append(statistics.fmean(values))
        candidates = [
            _posterior_summary(strategy, window, trade_counts[(window, strategy)], observations)
            for strategy, observations in sorted(by_strategy.items())
        ]
        eligible = [
            candidate for candidate in candidates
            if candidate["sessions"] >= _MIN_WINDOW_SESSIONS and candidate["rhat"] <= 1.2
        ]
        _mark_probability_best(eligible)
        top_candidate = max(eligible or candidates, key=lambda candidate: candidate["posterior_mean_r"], default=None)
        recommendation = None
        status = "NO_DATA" if not candidates else "INSUFFICIENT_DATA"
        if top_candidate:
            if top_candidate in eligible:
                all_candidates.extend(eligible)
                if top_candidate["prob_positive_pct"] >= 80 and top_candidate["prob_best_pct"] >= 70:
                    recommendation = _public_candidate(top_candidate)
                    status = "RECOMMENDED"
                else:
                    status = "NO_CLEAR_EDGE"
            window_rows.append({
                "label": window,
                "trade_count": sum(candidate["trades"] for candidate in candidates),
                "session_count": max((candidate["sessions"] for candidate in candidates), default=0),
                "status": status,
                "top_candidate": _public_candidate(top_candidate),
                "recommendation": recommendation,
                "strategies": [_public_candidate(candidate) for candidate in candidates],
            })
        else:
            window_rows.append({
                "label": window,
                "trade_count": 0,
                "session_count": 0,
                "status": status,
                "top_candidate": None,
                "recommendation": None,
                "strategies": [],
            })

    _mark_probability_best(all_candidates)
    overall_candidate = max(all_candidates, key=lambda candidate: candidate["posterior_mean_r"], default=None)
    overall_recommendation = None
    if overall_candidate and overall_candidate["prob_positive_pct"] >= 80 and overall_candidate["prob_best_pct"] >= 70:
        overall_recommendation = _public_candidate(overall_candidate)
    return {
        "method": "Robust Student-t Bayesian MCMC",
        "interval_minutes": _SESSION_WINDOW_MINUTES,
        "minimum_sessions": _MIN_WINDOW_SESSIONS,
        "minimum_edge_probability_pct": 80,
        "minimum_best_probability_pct": 70,
        "overall_recommendation": overall_recommendation,
        "overall_status": (
            "RECOMMENDED" if overall_recommendation else
            "NO_CLEAR_EDGE" if overall_candidate else
            "INSUFFICIENT_DATA"
        ),
        "windows": window_rows,
    }


def analyze_trades(rows: Sequence[dict[str, Any]], start_equity: float = 100000.0) -> dict[str, Any]:
    trades = _normalize(rows)
    if not trades:
        return {
            "ok": True,
            "trade_count": 0,
            "sample_warning": "No closed trades yet — place paper or live trades to unlock performance coaching.",
            "summary": None,
            "r_multiples": [],
            "breakdowns": {"strategy": [], "side": [], "symbol": [], "weekday": [], "hour_ist": []},
            "coaching": [],
            "strategy_windows": analyze_strategy_windows([]),
        }

    pnls = [trade["pnl"] for trade in trades]
    wins = [trade for trade in trades if trade["pnl"] > 0]
    losses = [trade for trade in trades if trade["pnl"] < 0]
    gross_wins = sum(trade["pnl"] for trade in wins)
    gross_losses = abs(sum(trade["pnl"] for trade in losses))
    net = sum(pnls)
    r_values = [trade["r_mult"] for trade in trades if trade["r_mult"] is not None]
    avg_r = statistics.fmean(r_values) if r_values else 0.0
    sd_r = statistics.stdev(r_values) if len(r_values) > 1 else 0.0
    sqn = avg_r / sd_r * math.sqrt(min(len(r_values), 100)) if sd_r > 1e-9 else 0.0
    equity = peak = max(1000.0, _number(start_equity, 100000.0))
    max_dd = 0.0
    win_streak = loss_streak = max_win_streak = max_loss_streak = 0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100 if peak > 0 else 0)
        if pnl > 0:
            win_streak += 1
            loss_streak = 0
            max_win_streak = max(max_win_streak, win_streak)
        elif pnl < 0:
            loss_streak += 1
            win_streak = 0
            max_loss_streak = max(max_loss_streak, loss_streak)
        else:
            win_streak = loss_streak = 0
    avg_win = gross_wins / len(wins) if wins else 0.0
    avg_loss = gross_losses / len(losses) if losses else 0.0
    strategy_breakdown = _breakdown(trades, "strategy")
    coaching = []
    if len(trades) < 20:
        coaching.append({"severity": "info", "title": "Small sample size", "detail": f"Only {len(trades)} closed trade(s) analyzed — treat conclusions as tentative until you reach ~20+ trades."})
    if net < 0:
        coaching.append({"severity": "high", "title": "Negative expectancy", "detail": f"Losing ₹{abs(net / len(trades)):,.0f} per trade on average (avg R {avg_r:+.2f}R). Tighten entry filters or reduce size until avg R > 0."})
    bad_stops = sum(value < -1.15 for value in r_values)
    if bad_stops:
        coaching.append({"severity": "high", "title": "Stops exceeded 1R", "detail": f"{bad_stops}/{len(trades)} trade(s) lost worse than -1.15R — check gap slippage or widened stop-losses."})
    avg_hold_win = statistics.fmean(t["hold_min"] for t in wins) if wins else 0.0
    avg_hold_loss = statistics.fmean(t["hold_min"] for t in losses) if losses else 0.0
    if wins and losses and avg_hold_loss > avg_hold_win * 1.4 and avg_hold_loss >= 15:
        coaching.append({"severity": "warn", "title": "Holding losers longer than winners", "detail": f"Losers held avg {avg_hold_loss:.0f}m vs winners {avg_hold_win:.0f}m. Review time-stop discipline."})
    if len(strategy_breakdown) >= 2 and strategy_breakdown[-1]["trades"] >= 3 and strategy_breakdown[-1]["net_pnl"] < 0:
        weak = strategy_breakdown[-1]
        coaching.append({"severity": "warn", "title": f"Weakest strategy: {weak['label']}", "detail": f"{weak['trades']} trade(s), WR {weak['win_rate_pct']:.1f}%, net ₹{weak['net_pnl']:,.0f} ({weak['avg_r']:+.2f}R avg)."})
    if not coaching:
        coaching.append({"severity": "good", "title": "No major execution leaks flagged", "detail": f"Profit factor {(gross_wins / gross_losses if gross_losses else 9.99):.2f}, SQN {sqn:.2f}, avg R {avg_r:+.2f}R. Keep sizing disciplined."})

    return {
        "ok": True,
        "trade_count": len(trades),
        "sample_warning": f"Tentative sample ({len(trades)} < 20 trades)." if len(trades) < 20 else None,
        "summary": {
            "net_pnl": round(net, 2),
            "total_fees": round(sum(trade["fees"] for trade in trades), 2),
            "win_rate_pct": round(len(wins) * 100 / len(trades), 1),
            "wins": len(wins),
            "losses": len(losses),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "payoff_ratio": round(avg_win / avg_loss, 2) if avg_loss else (9.99 if avg_win else 0.0),
            "profit_factor": round(gross_wins / gross_losses, 2) if gross_losses else (9.99 if gross_wins else 0.0),
            "expectancy_rs": round(net / len(trades), 2),
            "avg_r": round(avg_r, 3),
            "median_r": round(statistics.median(r_values), 3) if r_values else 0.0,
            "total_r": round(sum(r_values), 2),
            "sqn": round(sqn, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "avg_hold_win_min": round(avg_hold_win, 1),
            "avg_hold_loss_min": round(avg_hold_loss, 1),
        },
        "r_multiples": [round(value, 3) for value in r_values],
        "breakdowns": {
            "strategy": strategy_breakdown,
            "side": _breakdown(trades, "side"),
            "symbol": _breakdown(trades, "symbol")[:8],
            "weekday": _breakdown(trades, "weekday"),
            "hour_ist": sorted(_breakdown(trades, "hour_ist"), key=lambda item: item["label"]),
        },
        "coaching": coaching,
        "strategy_windows": analyze_strategy_windows(trades),
    }


def simulate_trades_mc(r_multiples: Sequence[float], risk_pct: float = 1.0, n_trades: int = 50, n_sims: int = 3000, start_equity: float = 100000.0, ruin_dd_pct: float = 30.0, seed: int = 7) -> dict[str, Any]:
    values = [_number(value) for value in r_multiples if value is not None]
    if len(values) < 5:
        return {"ok": False, "error": f"Need at least 5 closed trades with R-multiples for Monte Carlo (got {len(values)})."}
    risk = min(15.0, max(0.1, _number(risk_pct, 1.0)))
    steps = min(500, max(5, int(_number(n_trades, 50))))
    sims = min(10000, max(200, int(_number(n_sims, 3000))))
    initial = max(1000.0, _number(start_equity, 100000.0))
    ruin_limit = min(95.0, max(5.0, _number(ruin_dd_pct, 30.0)))
    rng = random.Random(int(seed))
    finals, drawdowns, streaks, paths = [], [], [], []
    ruin_count = 0
    threshold_hits = {10: 0, 20: 0, 30: 0}
    for sim in range(sims):
        equity = peak = initial
        max_dd = 0.0
        run = worst_run = 0
        path = [round(initial, 2)] if sim < 30 else None
        for _ in range(steps):
            r_mult = rng.choice(values)
            equity = max(0.0, equity + equity * risk / 100 * r_mult)
            peak = max(peak, equity)
            max_dd = max(max_dd, (peak - equity) / peak * 100 if peak else 0)
            run = run + 1 if r_mult < 0 else 0
            worst_run = max(worst_run, run)
            if path is not None:
                path.append(round(equity, 2))
            if equity <= 0:
                break
        finals.append(equity)
        drawdowns.append(max_dd)
        streaks.append(worst_run)
        ruin_count += max_dd >= ruin_limit
        for threshold in threshold_hits:
            threshold_hits[threshold] += max_dd >= threshold
        if path is not None:
            path.extend([path[-1]] * (steps + 1 - len(path)))
            paths.append(path)
    returns = [(final / initial - 1) * 100 for final in finals]
    return {
        "ok": True,
        "inputs": {
            "trades_sampled_from": len(values),
            "risk_pct": round(risk, 2),
            "n_trades": steps,
            "n_sims": sims,
            "start_equity": round(initial, 2),
            "ruin_dd_pct": round(ruin_limit, 1),
            "avg_r": round(statistics.fmean(values), 3),
        },
        "final_equity": {f"p{p:02d}": round(_percentile(finals, p), 2) for p in (5, 50, 95)},
        "return_pct": {f"p{p:02d}": round(_percentile(returns, p), 1) for p in (5, 50, 95)},
        "max_drawdown_pct": {f"p{p}": round(_percentile(drawdowns, p), 2) for p in (50, 90, 95, 99)},
        "prob_drawdown_pct": {str(k): round(v * 100 / sims, 1) for k, v in threshold_hits.items()},
        "risk_of_ruin_pct": round(ruin_count * 100 / sims, 2),
        "worst_loss_streak": {"p50": int(round(_percentile(streaks, 50))), "p95": int(round(_percentile(streaks, 95)))},
        "sample_paths": paths,
    }


def main() -> int:
    payload = json.loads(sys.stdin.read() or "{}")
    if str(payload.get("action") or "review").lower() == "montecarlo":
        result = simulate_trades_mc(
            payload.get("r_multiples") or [],
            payload.get("risk_pct", 1.0),
            payload.get("n_trades", 50),
            payload.get("n_sims", 3000),
            payload.get("start_equity", 100000.0),
            payload.get("ruin_dd_pct", 30.0),
        )
    else:
        result = analyze_trades(payload.get("trades") or [], payload.get("start_equity", 100000.0))
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
