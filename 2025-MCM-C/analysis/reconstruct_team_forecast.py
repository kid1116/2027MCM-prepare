"""Reconstruct Team 130's two-stage forecasts from the COMAP data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from olympic_model import COLORS, MODERN, ROOT, OlympicData


OUTPUT = ROOT / 'output' / 'team_reconstruction'
TARGETS = ('Gold', 'Total')
HISTORICAL_FORECASTS = (2008, 2012, 2016, 2020, 2024)
GRID = [(alpha, decay) for alpha in (0.05, 0.30, 1.00) for decay in (0.0, 0.15)]
REFERENCE_NOCS = {'AIN': 'Individual Neutral Athletes', 'EOR': 'Refugee Olympic Team'}
CONTINUITY = {'LIB': 'LBN', 'ROT': 'EOR'}
FEATURES = (
    'Log(1 + prior gold)', 'Log(1 + prior total)',
    'Log(1 + two-edition mean gold)', 'Log(1 + two-edition mean total)',
    'Prior athlete count', 'Prior sport count', 'Log ratio of prior two athlete counts (+1)',
    'Host flag', 'Global event-count ratio', 'Delegation-weighted event-count ratio',
)


def prepare_inputs(data):
    athletes = data.modern_rows.assign(NOC=data.modern_rows.NOC.replace(CONTINUITY))
    official = data.medal_source.assign(NOC=data.medal_source.NOC.replace(CONTINUITY))
    roster = {y: sorted(rows.NOC.unique()) for y, rows in athletes.groupby('Year')}
    nocs = pd.Index(sorted(set(athletes.NOC) | set(official.NOC)), name='NOC')
    panel = pd.MultiIndex.from_product([MODERN, nocs], names=['Year', 'NOC'])
    counts = (official.groupby(['Year', 'NOC'])[list(TARGETS)].sum()
              .reindex(panel, fill_value=0).astype(float))
    size = (athletes.drop_duplicates(['Year', 'NOC', 'Name', 'Sex'])
            .groupby(['Year', 'NOC']).size().reindex(panel, fill_value=0))
    breadth = athletes.groupby(['Year', 'NOC']).Sport.nunique().reindex(panel, fill_value=0)
    podiums = athletes[athletes.Medal.isin(COLORS)].drop_duplicates(
        ['Year', 'NOC', 'Sport', 'Event', 'Medal'])
    entries = athletes.drop_duplicates(['Year', 'NOC', 'Sport', 'Event'])
    sport_counts = [
        rows.groupby(['Year', 'NOC', 'Sport']).size().unstack(fill_value=0)
        .reindex(index=panel, columns=data.sports, fill_value=0)
        for rows in (podiums, entries)
    ]
    programme = data.program.copy()
    programme[2028] = programme[2024]
    designs = {}
    for year in MODERN[2:] + [2028]:
        last, older = year - 4, year - 8
        index = pd.Index(roster[last], name='NOC')
        previous = counts.loc[last].loc[index].to_numpy()
        two_editions = (previous + counts.loc[older].loc[index].to_numpy()) / 2
        previous_size = size.loc[last].loc[index].to_numpy()
        old_size = size.loc[older].loc[index].to_numpy()
        mix, entry_mix = [(s.loc[last].loc[index] + s.loc[older].loc[index]).to_numpy()
                          for s in sport_counts]
        mix = np.where(mix.sum(axis=1, keepdims=True) > 0, mix, entry_mix)
        last_programme, current_programme = programme[[last, year]].to_numpy().T
        global_ratio = current_programme.sum() / last_programme.sum()
        exposure_before = mix @ last_programme
        exposure_ratio = np.divide(mix @ current_programme, exposure_before,
                                   out=np.full(len(index), global_ratio), where=exposure_before > 0)
        designs[year] = pd.DataFrame(np.column_stack([
            np.log1p(previous), np.log1p(two_editions), previous_size, breadth.loc[last].loc[index],
            np.log((previous_size + 1) / (old_size + 1)), index == data.host[year],
            np.full(len(index), global_ratio), exposure_ratio,
        ]), index=index, columns=FEATURES)
    return designs, counts, programme


def fit_regression(x, y, weights, penalty, *, logistic):
    """Minimize weighted mean negative log likelihood plus a slope-only ridge."""
    design = np.column_stack([np.ones(len(x)), x])
    weights = weights / weights.sum()
    ridge = np.r_[0, np.full(x.shape[1], penalty)]
    average = max(float(weights @ y), 1e-8)
    coefficients = np.zeros(design.shape[1])
    coefficients[0] = (np.log(average / (1 - average)) if logistic else np.log(average))

    def objective(value):
        eta = design @ value
        if logistic:
            loss = np.logaddexp(0, eta) - y * eta
        else:
            if eta.max() > 600:
                return np.inf
            loss = np.exp(eta) - y * eta
        return weights @ loss + (ridge * value) @ value / 2

    for _ in range(100):
        eta = design @ coefficients
        expected = np.exp(-np.logaddexp(0, -eta)) if logistic else np.exp(eta)
        variance = expected * (1 - expected) if logistic else expected
        gradient = design.T @ (weights * (expected - y)) + ridge * coefficients
        if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
            return coefficients
        hessian = (design.T * (weights * variance)) @ design + np.diag(ridge)
        step = np.linalg.solve(hessian, gradient)
        decrement = gradient @ step
        if decrement < 1e-14:
            return coefficients
        loss = objective(coefficients)
        step_size = 1.0
        while objective(coefficients - step_size * step) > loss - 1e-4 * step_size * decrement:
            step_size *= 0.5
        coefficients -= step_size * step
    raise RuntimeError('Penalized regression did not converge.')


def fit_candidates(designs, observed, year):
    past_years = [y for y in designs if y < year]
    training = pd.concat([designs[y] for y in past_years], keys=past_years)
    outcomes = pd.concat([observed[y] for y in past_years]).to_numpy()
    location, scale = training.mean(), training.std(ddof=0).replace(0, 1)
    x = ((training - location) / scale).to_numpy()
    test = ((designs[year] - location) / scale).to_numpy()
    test = np.column_stack([np.ones(len(test)), test])
    age = (year - training.index.get_level_values(0).to_numpy()) / 4
    predictions = np.empty((len(GRID), len(test), len(TARGETS)))

    for col, y in enumerate(outcomes.T):
        positive = y > 0
        for decay in sorted({decay for _, decay in GRID}):
            weights = np.exp(-decay * age)
            logit = fit_regression(x, positive, weights, 1 / (0.35 * weights.sum()), logistic=True)
            probability = np.exp(-np.logaddexp(0, -(test @ logit)))
            for index, (alpha, candidate_decay) in enumerate(GRID):
                if candidate_decay == decay:
                    poisson = fit_regression(x[positive], y[positive] - 1, weights[positive],
                                             alpha, logistic=False)
                    predictions[index, :, col] = probability * (1 + np.exp(test @ poisson))
    return predictions


def reconcile(raw, gold_budget, total_budget):
    total = total_budget * raw[:, 1] / raw[:, 1].sum()
    low, high = 0.0, np.max(total / raw[:, 0])
    for _ in range(64):
        midpoint = (low + high) / 2
        if np.minimum(midpoint * raw[:, 0], total).sum() < gold_budget:
            low = midpoint
        else:
            high = midpoint
    gold = np.minimum(high * raw[:, 0], total)
    return np.column_stack([gold, total])


def distribution(means, calibration_means, actuals, benchmark):
    """Compute two integer endpoints and three comparison probabilities per mean."""
    errors = (actuals - calibration_means) / np.sqrt(calibration_means + 0.75)
    result = np.empty((*means.shape, 5))
    for col, errors_for_target in enumerate(errors.T):
        order = np.argsort(errors_for_target, kind='stable')
        historical_log_means = np.log1p(calibration_means[order, col])
        for index, mean in enumerate(means[:, col]):
            samples = np.maximum(0, np.floor(mean + np.sqrt(mean + 0.75) * errors_for_target[order] + 0.5))
            weights = np.exp(-0.5 * ((np.log1p(mean) - historical_log_means) / 0.55) ** 2)
            weights /= weights.sum()
            lower, upper = samples[np.searchsorted(np.cumsum(weights), [0.05, 0.95])]
            center = np.floor(mean + 0.5)
            actual = benchmark[index, col]
            result[index, col] = [min(lower, center), max(upper, center),
                                  weights[samples > actual].sum(), weights[samples == actual].sum(),
                                  weights[samples < actual].sum()]
    return result


def rolling_forecasts(data):
    designs, counts, programme = prepare_inputs(data)
    observed = {y: counts.loc[y].loc[designs[y].index] for y in designs if y <= 2024}
    event_counts = programme.sum()
    medal_per_event = counts.Total.groupby('Year').sum() / event_counts.loc[MODERN]
    past_scores, past_means, past_counts, backtest = [], [], [], []
    for year in (*HISTORICAL_FORECASTS, 2028):
        candidates = fit_candidates(designs, observed, year)
        chosen = (np.argmin(np.mean(past_scores, axis=0), axis=0) if past_scores
                  else np.zeros(len(TARGETS), dtype=int))
        raw = np.column_stack([candidates[chosen[col], :, col] for col in range(len(TARGETS))])
        gold_budget = int(event_counts.loc[year])
        total_budget = float(gold_budget * medal_per_event.loc[[year - 4, year - 8, year - 12]].mean())
        means = reconcile(raw, gold_budget, total_budget)
        choices = {target: dict(zip(('alpha', 'decay'), GRID[index]))
                   for target, index in zip(TARGETS, chosen)}
        if year == 2028:
            roster = designs[year].index
            paris = counts.loc[2024].loc[roster].to_numpy()
            estimates = distribution(means, np.vstack(past_means), np.vstack(past_counts), paris)
            return roster, paris, means, estimates, pd.DataFrame(backtest), choices, gold_budget, total_budget

        actual = observed[year].to_numpy()
        row = {'Year': year, 'Delegations': len(actual), 'Events': gold_budget, 'TotalBudget': total_budget}
        if past_means:
            intervals = distribution(means, np.vstack(past_means), np.vstack(past_counts), actual)[:, :, :2]
            covered = (actual >= intervals[:, :, 0]) & (actual <= intervals[:, :, 1])
        for col, target in enumerate(TARGETS):
            row[f'{target}Alpha'] = choices[target]['alpha']
            row[f'{target}Decay'] = choices[target]['decay']
            row[f'{target}RawMAE'] = np.abs(actual[:, col] - raw[:, col]).mean()
            row[f'{target}BudgetMAE'] = np.abs(actual[:, col] - means[:, col]).mean()
            row[f'{target}Covered'] = int(covered[:, col].sum()) if past_means else None
        backtest.append(row)
        past_scores.append(np.abs(candidates - actual).mean(axis=1))
        past_means.append(means)
        past_counts.append(actual)


def forecast_table(data, roster, paris, means, estimates):
    names = data.names | REFERENCE_NOCS
    table = pd.DataFrame({'NOC': roster, 'Delegation': [names.get(noc, noc) for noc in roster]})
    for col, target in enumerate(TARGETS):
        table[f'{target}Paris'] = paris[:, col].astype(int)
        table[f'{target}Mean'] = means[:, col]
        for position, label in enumerate(('Low90', 'High90', 'PIncrease', 'PTie', 'PDecrease')):
            values = estimates[:, col, position]
            table[f'{target}{label}'] = values.astype(int) if position < 2 else values
    table = table.sort_values(['TotalMean', 'GoldMean', 'NOC'], ascending=[False, False, True])
    reference = table.NOC.isin(REFERENCE_NOCS)
    rank = pd.Series(pd.NA, index=table.index, dtype='Int64')
    rank.loc[~reference] = np.arange(1, (~reference).sum() + 1)
    table.insert(0, 'TotalRank', rank)
    table.insert(1, 'Scope', np.where(reference, 'Reference', 'Ranked'))
    return pd.concat([table.loc[~reference], table.loc[reference]], ignore_index=True)


def compare_appendix(table, pdf):
    from pypdf import PdfReader

    pages = PdfReader(pdf).pages
    appendix = '\n'.join(pages[i].extract_text() for i in (20, 21))
    lines = re.findall(r'(?m)^(\d+) +([A-Z]{3}) +[^\n]+? +(\d+\.\d+) *\[(\d+)-(\d+)\]'
                       r' +(\d+\.\d+) *\[(\d+)-(\d+)\]', appendix)
    published_columns = [f'PDF{target}{field}' for target in TARGETS for field in ('Mean', 'Low90', 'High90')]
    comparison = pd.DataFrame(lines, columns=['PDFTotalRank', 'NOC', *published_columns])
    comparison[['PDFTotalRank', *published_columns]] = comparison[['PDFTotalRank', *published_columns]].apply(pd.to_numeric)
    assert comparison.PDFTotalRank.tolist() == list(range(1, 71))
    comparison = comparison.merge(table, on='NOC', validate='one_to_one')
    assert len(comparison) == 70
    for target in TARGETS:
        for field in ('Mean', 'Low90', 'High90'):
            comparison[f'{target}{field}Difference'] = comparison[f'{target}{field}'] - comparison[f'PDF{target}{field}']
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-pdf', type=Path, help='Original Team 130 PDF for Appendix A comparison.')
    args = parser.parse_args()
    data = OlympicData()
    roster, paris, means, estimates, backtest, choices, gold_budget, total_budget = rolling_forecasts(data)
    forecast = forecast_table(data, roster, paris, means, estimates)
    assert forecast.NOC.is_unique and forecast.Scope.value_counts().to_dict() == {'Ranked': 204, 'Reference': 2}
    assert np.isfinite(means).all() and (means >= 0).all() and (means[:, 0] <= means[:, 1]).all()
    assert np.allclose(means.sum(axis=0), [gold_budget, total_budget])
    assert (estimates[:, :, 0] >= 0).all() and (estimates[:, :, 0] <= estimates[:, :, 1]).all()
    assert np.allclose(estimates[:, :, 2:].sum(axis=2), 1)

    audit = {
        'forecast_type': 'Independent reconstruction from the PDF description and COMAP data',
        'roster': '2024 observed rosters; both reference entries are included in budget normalization',
        'budget': {'gold': gold_budget, 'total': total_budget},
        'features': FEATURES,
        'training': 'From 2000; train and predict on the previous edition roster, and standardize across training rows',
        'feature_transform': 'Use log(1 + count) for lagged medal counts and their two-edition means. Chosen after comparing historical errors with raw and square-root counts; the four-edition summary is a reconstruction diagnostic, not a separate test of transformation choice',
        'zero_history': 'An absent NOC has zero lagged medals and athletes',
        'continuity': {**CONTINUITY, 'ROC': 'RUS'},
        'sport_mix': 'Last two editions of deduplicated athlete podiums by NOC, sport group, event and medal color; delegation-event entries when there are no podiums',
        'programme_features': 'Target-to-prior ratios of total events and sport-mix-weighted events; use the global ratio if the weighted prior count is zero',
        'tuning': 'Mean of earlier raw MAE by edition; 2008 seed; deterministic ties in grid order',
        'parameters_2028': choices,
        'intervals': 'Marginal 90% historical residual intervals using 2008–2024; round half up and clip at zero',
        'rounding': 'Budgets retain their decimal precision; CSV values are rounded only on export',
        'pdf_four_edition_mae': {'GoldBudgetMAE': 0.634, 'TotalBudgetMAE': 1.419},
        'reconstruction_four_edition_mae': backtest.loc[backtest.Year.ge(2012),
            ['GoldRawMAE', 'TotalRawMAE', 'GoldBudgetMAE', 'TotalBudgetMAE']].mean().to_dict(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.reference_pdf:
        comparison = compare_appendix(forecast, args.reference_pdf)
        audit['pdf_sha256'] = hashlib.sha256(args.reference_pdf.read_bytes()).hexdigest()
        audit['comparison_to_pdf'] = {
            target: {
                'mean_absolute_gap': comparison[f'{target}MeanDifference'].abs().mean(),
                'matching_display_means': int((comparison[f'{target}Mean'].round(1) == comparison[f'PDF{target}Mean']).sum()),
                'matching_intervals': int(((comparison[f'{target}Low90Difference'] == 0) &
                                            (comparison[f'{target}High90Difference'] == 0)).sum()),
            } for target in TARGETS
        }
        comparison.to_csv(OUTPUT / 'comparison_to_pdf_top70.csv', index=False, float_format='%.6f', encoding='utf-8-sig')
    forecast.to_csv(OUTPUT / 'forecast_2028_329_events.csv', index=False, float_format='%.6f', encoding='utf-8-sig')
    backtest.to_csv(OUTPUT / 'rolling_backtest.csv', index=False, float_format='%.6f', encoding='utf-8-sig')
    (OUTPUT / 'audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in audit.items() if k.endswith('mae') or k == 'comparison_to_pdf'}, indent=2))


if __name__ == '__main__':
    main()
