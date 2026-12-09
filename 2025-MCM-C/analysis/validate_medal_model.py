"""Validate the final forecast outputs and reconstruct the MATLAB benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = (1.0, 0.65, 0.65**2)
HOLDOUTS = (2016, 2020, 2024)
MEDALS = ["Gold", "Total"]


def weighted_counts(histories, roster):
    """Average medal counts conditional on a delegation having taken part."""
    scores = pd.DataFrame(0.0, index=roster, columns=MEDALS)
    available = pd.Series(0.0, index=roster)
    for weight, past in zip(WEIGHTS, histories):
        present = roster.intersection(past.index)
        scores.loc[present] += weight * past.loc[present, MEDALS]
        available.loc[present] += weight
    return scores.div(available.where(available > 0), axis=0).fillna(0)


def matlab_reference(panel):
    by_year = {year: rows.set_index("NOC") for year, rows in panel.groupby("Year")}
    host_ratios = []
    reports = []
    for year in range(2004, 2025, 4):
        actual = by_year[year]
        histories = [by_year[year - 4 * lag] for lag in range(1, 4)]
        baseline = histories[0][MEDALS].reindex(actual.index).fillna(0)
        weighted = weighted_counts(histories, actual.index)

        host = actual.index[actual.Host].item()
        multiplier = float(np.median(host_ratios)) if host_ratios else 1.0
        host_expected = weighted.loc[host, "Total"]
        host_observed = actual.loc[host, "Total"]
        if host_expected > 0:
            host_ratios.append(host_observed / host_expected)
        if year not in HOLDOUTS:
            continue

        forecast_roster = histories[0].index.union(histories[1].index).union(histories[2].index)
        host_adjusted = weighted_counts(histories, forecast_roster).Total
        host_adjusted.loc[host] *= multiplier
        events = [rows.Programme_events.iloc[0] for rows in histories]
        historical_total = sum(rows.Total.sum() for rows in histories)
        pool = int(np.floor(events[0] * historical_total / sum(events) + 0.5))
        normalized = pool * host_adjusted / host_adjusted.sum()

        reports.append({
            "Year": year,
            "V0 Gold": (baseline.Gold - actual.Gold).abs().mean(),
            "V0 Total": (baseline.Total - actual.Total).abs().mean(),
            "V1 Gold": (weighted.Gold - actual.Gold).abs().mean(),
            "V1 Total": (weighted.Total - actual.Total).abs().mean(),
            "V2 Total": (host_adjusted.reindex(actual.index).fillna(0) - actual.Total).abs().mean(),
            "V3 Total": (normalized.reindex(actual.index).fillna(0) - actual.Total).abs().mean(),
            "Host": host,
            "Host factor": multiplier,
            "V1 host": host_expected,
            "V2 host": host_expected * multiplier,
            "Actual host": host_observed,
            "Pool": pool,
        })
    return pd.DataFrame(reports).set_index("Year")


def audit_outputs(output, panel):
    summary = json.loads((output / "results.json").read_text(encoding="utf-8"))
    forecast = pd.read_csv(output / "medal_table_2028.csv").set_index("NOC")
    sports = pd.read_csv(output / "sport_medal_forecasts.csv")
    first = pd.read_csv(output / "first_medal_odds.csv").set_index("NOC")
    portfolio = pd.read_csv(output / "portfolio_risk.csv").set_index("NOC")
    assert forecast.index.is_unique
    assert set(forecast.index) == set(panel.loc[panel.Year == 2024, "NOC"])
    assert set(first.index) == set(forecast.index[forecast.Never_medaled])
    assert len(first) == summary["first"]["n"]
    assert np.isclose(first.P_any_medal.sum(), summary["first"]["mean"], rtol=0, atol=0.004)
    assert np.isclose(sum(summary["first"]["distribution"].values()), 1)
    for prefix in ("Gold", "Total"):
        assert (forecast[f"{prefix}_low90"] >= 0).all()
        assert (forecast[f"{prefix}_high90"] >= forecast[f"{prefix}_low90"]).all()
        p_up = forecast[f"P_{prefix.lower()}_up"]
        p_down = forecast[f"P_{prefix.lower()}_down"]
        assert ((p_up >= 0) & (p_down >= 0) & (p_up + p_down <= 1.0001)).all()
    assert (forecast.Total_mean >= forecast.Gold_mean).all()
    assert np.isclose(forecast.Gold_mean.sum(), summary["supply"]["Gold"], rtol=0, atol=0.011)
    assert np.isclose(forecast.Total_mean.sum(), sum(summary["supply"].values()), rtol=0, atol=0.011)
    assert np.allclose(sports.groupby("NOC").expected.sum().reindex(forecast.index),
                       forecast.Total_mean, rtol=0, atol=0.003)
    assert np.allclose(portfolio.total.reindex(forecast.index), forecast.Total_mean, atol=0.0001)
    return summary, forecast, sports, portfolio


def print_diagnostics(summary, forecast, sports, portfolio):
    print("\nForecast and sport allocations reconcile to the medal pools.")
    backtests = pd.DataFrame([{"Year": row["year"], **row["model"]} for row in summary["backtests"]])
    print("\nMean forecast metrics across editions")
    print(backtests.drop(columns="Year").mean().round(4).to_string())
    print("\nLargest programme concentrations among teams with at least two expected medals")
    top = sports.merge(portfolio[["top"]], left_on="NOC", right_index=True)
    top = top[top.sport.eq(top.top)].set_index("NOC")
    constrained = portfolio[portfolio.total >= 2].nlargest(10, "top_share").copy()
    top_shortlist = top.loc[constrained.index]
    # Under unchanged sport-level shares, reducing the schedule removes the
    # same fraction of the top sport's expected medals as it does events.
    constrained["loss_of_two_top_events"] = top_shortlist.expected * np.minimum(2, top_shortlist.events) / top_shortlist.events
    print(constrained.round(3).to_string())
    print("\nIllustrative top sport portfolios")
    selected = ["USA", "CHN", "JPN", "AUS", "KEN", "JAM", "ETH", "GEO", "CAN"]
    top_sports = (sports[sports.NOC.isin(selected)].sort_values("expected", ascending=False)
                  .groupby("NOC").head(3))
    print(top_sports[["NOC", "sport", "events", "expected", "share"]]
          .sort_values(["NOC", "expected"], ascending=[True, False]).round(3).to_string(index=False))
    print("\nLargest directional probabilities among teams with at least ten Paris medals")
    established = forecast[forecast.Total_2024 >= 10]
    for field in ["P_gold_up", "P_gold_down", "P_total_up", "P_total_down"]:
        print(established.nlargest(4, field)[["Country", field]].round(3).to_string(index=False))


def parameter_diagnostics():
    from olympic_model import (CALIBRATION, NATIONAL_BLEND, RECENCY, TEST,
                               OlympicData, calibrate_novices, expectation, metrics)

    data = OlympicData()
    scales = {year: calibrate_novices(data, TEST[:i]) for i, year in enumerate(TEST)}
    scale_2028 = calibrate_novices(data, TEST)
    roster_2028 = data.roster[2024]
    settings = [(RECENCY, NATIONAL_BLEND)]
    settings.extend((decay, NATIONAL_BLEND) for decay in [0.55, 0.65])
    settings.extend((RECENCY, blend) for blend in [0.0, 0.25, 0.75])
    rows = []
    for recency, blend in settings:
        scores = []
        for year in TEST:
            roster = data.roster[year - 4]
            q, supply, _ = data.forecast(year, roster, data.lagged_program(year), scales[year],
                                         recency=recency, blend=blend)
            union = data.mask(roster | data.roster[year])
            score = metrics(expectation(q, supply), data.official[data.yindex[year]], union)
            scores.append({"year": year, **score})
        scores = pd.DataFrame(scores)
        early = scores[scores.year.isin(CALIBRATION)]
        late = scores[~scores.year.isin(CALIBRATION)]
        q, supply, _ = data.forecast(2028, roster_2028, data.program[2024], scale_2028,
                                     recency=recency, blend=blend)
        total_2028 = expectation(q, supply).sum(axis=1)
        rows.append({"decay": recency, "blend": blend,
                     "early_gold_MAE": early.gold_mae.mean(),
                     "early_total_MAE": early.total_mae.mean(),
                     "late_gold_MAE": late.gold_mae.mean(),
                     "late_total_MAE": late.total_mae.mean(),
                     "USA_total_2028": total_2028[data.index["USA"]],
                     "CHN_total_2028": total_2028[data.index["CHN"]]})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "model")
    parser.add_argument("--parameters", action="store_true", help="test adjacent recency and pooling settings")
    args = parser.parse_args()

    panel = pd.read_csv(ROOT / "output" / "data_analysis" / "delegation_edition_1992_2024.csv")
    reference = matlab_reference(panel)
    print("MATLAB benchmark reconstruction (actual-roster scoring)")
    print(reference.round(4).to_string())
    print("\nAverage benchmark MAE")
    print(reference.iloc[:, :6].mean().round(4).to_string())
    print_diagnostics(*audit_outputs(args.output, panel))
    if args.parameters:
        print("\nParameter sensitivity at central strength, holding novice calibration fixed")
        print(parameter_diagnostics().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
