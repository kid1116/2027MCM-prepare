from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '2025_Problem_C_Data'
OUTPUT = ROOT / 'output' / 'model'
COLORS = ['Gold', 'Silver', 'Bronze']
MODERN = list(range(1992, 2025, 4))
TEST = list(range(2004, 2025, 4))
CALIBRATION = TEST[:3]
RECENCY = 0.45
NATIONAL_BLEND = 0.50
HOST_NAMES = {
    'Spain': 'ESP', 'United States': 'USA', 'Australia': 'AUS', 'Greece': 'GRE',
    'China': 'CHN', 'United Kingdom': 'GBR', 'Brazil': 'BRA', 'Japan': 'JPN',
    'France': 'FRA',
}
NOC_ALIASES = {
    'British West Indies': 'WIF', 'Ceylon': 'SRI', 'FR Yugoslavia': 'FRY',
    'Independent Olympic Athletes': 'IOA', 'Independent Olympic Participants': 'IOP',
    'Mixed team': 'ZZX', 'ROC': 'RUS', 'Russian Empire': 'RU1', 'Taiwan': 'TPE',
    'United Team of Germany': 'EUA', 'Russia': 'RUS',
}
SPORT_ALIASES = {
    'Synchronized Swimming': 'Artistic Swimming', 'Canoeing': 'Canoeing',
    'Canoe Slalom': 'Canoeing', 'Canoe Sprint': 'Canoeing',
    'Equestrianism': 'Equestrian', 'Field hockey': 'Hockey',
    'Baseball': 'Baseball and Softball', 'Softball': 'Baseball and Softball',
    'Baseball/Softball': 'Baseball and Softball', '3x3 Basketball': 'Basketball',
    'Artistic Gymnastics': 'Gymnastics', 'Rhythmic Gymnastics': 'Gymnastics',
    'Trampoline Gymnastics': 'Gymnastics', 'Trampolining': 'Gymnastics',
    'Beach Volleyball': 'Volleyball', 'Rugby': 'Rugby Sevens',
}
NEW_SPORTS = ['Baseball and Softball', 'Cricket', 'Flag football', 'Lacrosse', 'Squash']
TEAM_SPORTS = {'Baseball and Softball', 'Basketball', 'Cricket', 'Flag football', 'Football',
               'Handball', 'Hockey', 'Lacrosse', 'Rugby Sevens', 'Volleyball', 'Water Polo'}
DOUBLE_BRONZE = {'Boxing', 'Judo', 'Taekwondo', 'Wrestling', 'Karate'}
SPECIAL = {'AIN', 'EOR', 'ROT', 'IOA', 'IOP', 'EUN', 'FRY', 'SCG', 'YUG', 'ZZX'}
# Groups lacking modern information receive only a small, participation-based prior.
PRIOR_MASS = 2.0


def sport_group(name):
    return 'Cycling' if name.startswith('Cycling') else SPORT_ALIASES.get(name, name)


def athlete_sports(rows):
    sport = rows.Sport.copy()
    marathon = rows.Event.str.contains(r'10\s*(?:km|kilomet)|open water', case=False, regex=True)
    swim = sport.isin(['Swimming', 'Marathon Swimming, Swimming'])
    sport.loc[swim & marathon] = 'Marathon Swimming'
    sport.loc[swim & ~marathon] = 'Swimming'
    triathlon = sport.eq('Cycling Road, Triathlon')
    sport.loc[triathlon & rows.Event.str.endswith('Individual')] = 'Triathlon'
    sport.loc[triathlon & ~rows.Event.str.endswith('Individual')] = 'Cycling Road'
    sport.loc[sport.eq('3x3 Basketball, Basketball')] = 'Basketball'
    cycling = sport.str.startswith('Cycling') & sport.str.contains(',')
    sport.loc[cycling] = 'Cycling'
    return sport


class OlympicData:
    def __init__(self):
        a = pd.read_csv(DATA / 'summerOly_athletes.csv', keep_default_na=False)
        m = pd.read_csv(DATA / 'summerOly_medal_counts.csv')
        p = pd.read_csv(DATA / 'summerOly_programs.csv', encoding='cp1252')
        h = pd.read_csv(DATA / 'summerOly_hosts.csv')
        self.host = {int(row.Year): HOST_NAMES[row.Host.split(',')[-1].strip().split(' (')[0]]
                     for row in h.itertuples() if int(row.Year) in MODERN + [2028]}
        a['Team'] = a.Team.str.strip()
        a['Base'] = a.Team.str.replace(r'-\d+$', '', regex=True)
        a['NOC'] = a.NOC.replace({'ROC': 'RUS'})
        names = (a.groupby(['Base', 'NOC']).size().reset_index(name='Rows')
                 .sort_values(['Rows', 'NOC'], ascending=[False, True])
                 .drop_duplicates('Base').set_index('Base').NOC.to_dict())
        names.update(NOC_ALIASES)
        original_names = m.NOC.str.strip()
        m['NOC'] = original_names.map(names)
        assert m.NOC.notna().all(), sorted(set(original_names[m.NOC.isna()]))
        # The official table uses successor-delegation codes in the modern period.
        a.loc[a.Year.isin([1996, 2000]) & a.NOC.eq('YUG'), 'NOC'] = 'FRY'
        m.loc[m.Year.isin([1996, 2000]) & original_names.eq('Yugoslavia'), 'NOC'] = 'FRY'
        self.medal_source = m.copy()
        self.first = m[m.Total.gt(0)].groupby('NOC').Year.min().to_dict()
        self.roster = {int(y): set(rows.NOC) - SPECIAL for y, rows in a.groupby('Year')}
        self.names = (a[a.Year.eq(2024)].groupby(['NOC', 'Base']).size().reset_index(name='Rows')
                      .sort_values('Rows', ascending=False).drop_duplicates('NOC')
                      .set_index('NOC').Base.to_dict())
        self.names.update({'RUS': 'Russia', 'BLR': 'Belarus', 'CZE': 'Czech Republic',
                           'GBR': 'Great Britain', 'KOR': 'South Korea', 'PRK': 'North Korea',
                           'CAF': 'Central African Republic'})
        self.all_athletes = a
        self.nocs = sorted(set.union(*(self.roster[y] for y in MODERN)) |
                           (set(m.loc[m.Year.isin(MODERN), 'NOC']) - SPECIAL))
        self.index = {code: i for i, code in enumerate(self.nocs)}
        self.yindex = {year: i for i, year in enumerate(MODERN)}

        modern = a[a.Year.isin(MODERN)].copy()
        modern['Sport'] = athlete_sports(modern)
        modern['Discipline'] = modern.Sport
        modern['Sport'] = modern.Sport.map(sport_group)
        p['Sport'] = p.Sport.str.replace('\u00a0', ' ').str.strip()
        p['Group'] = np.where(p.Sport.eq('Aquatics'), p.Discipline, p.Sport.map(sport_group))
        p = p[~p.Sport.str.startswith('Total ')]
        self.program = (p.groupby('Group')[[str(y) for y in MODERN]]
                        .agg(lambda s: pd.to_numeric(s, errors='coerce').fillna(0).sum()))
        self.program.columns = MODERN
        self.sports = sorted(set(NEW_SPORTS) | set(self.program.index[self.program.sum(axis=1).gt(0)]))
        self.sindex = {name: i for i, name in enumerate(self.sports)}
        self.program = self.program.reindex(self.sports, fill_value=0).astype(int)
        self.modern_rows = modern
        shape = (len(MODERN), len(self.sports), len(self.nocs))
        self.entries = np.zeros(shape)
        self.athletes = np.zeros((len(MODERN), len(self.nocs)))
        self.raw = np.zeros(shape + (3,))
        self.official = np.zeros((len(MODERN), len(self.nocs), 3))

        # Repeated entries by the same delegation in an event count once for the prior.
        for (y, s, c), rows in modern.groupby(['Year', 'Sport', 'NOC']):
            if c in self.index and s in self.sindex:
                self.entries[self.yindex[y], self.sindex[s], self.index[c]] = rows.Event.nunique()
        for (y, c), rows in modern.groupby(['Year', 'NOC']):
            if c in self.index:
                self.athletes[self.yindex[y], self.index[c]] = rows[['Name', 'Sex']].drop_duplicates().shape[0]

        winners = modern[modern.Medal.isin(COLORS) & modern.Sport.isin(self.sports)].copy()
        # A numbered crew remains distinct. An unnumbered same-NOC podium tie
        # may collapse here and is recovered in the national calibration below.
        # For wrestling and boxing, an NOC can enter at most one per category.
        winners = winners.drop_duplicates(['Year', 'Sport', 'NOC', 'Event', 'Medal', 'Team'])
        self.winners = winners
        for (y, s, c, k), count in winners.groupby(['Year', 'Sport', 'NOC', 'Medal']).size().items():
            if c in self.index:
                self.raw[self.yindex[y], self.sindex[s], self.index[c], COLORS.index(k)] = count
        official = m[m.Year.isin(MODERN)].groupby(['Year', 'NOC'])[COLORS].sum()
        for (y, c), row in official.iterrows():
            if c in self.index:
                self.official[self.yindex[y], self.index[c]] = row.to_numpy()

        raw_by_country = self.raw.sum(axis=1)
        multiplier = np.divide(self.official, raw_by_country, out=np.zeros_like(self.official),
                               where=raw_by_country != 0)
        self.medals = self.raw * multiplier[:, None, :, :]
        # When a color has no athlete-row match, infer its sport profile from
        # that NOC's other podiums, then from its entries in that edition.
        for y, c, k in np.argwhere((self.official > 0) & (raw_by_country == 0)):
            weights = self.raw[y, :, c, :].sum(axis=1)
            if weights.sum() == 0:
                weights = self.entries[y, :, c]
            if weights.sum() == 0:
                weights = self.program[MODERN[y]].to_numpy()
            self.medals[y, :, c, k] = self.official[y, c, k] * weights / weights.sum()
        assert np.allclose(self.medals.sum(axis=1), self.official)
        self.audit = {
            'athlete_rows': len(a), 'modern_rows': len(modern), 'modern_medalist_rows': int(modern.Medal.isin(COLORS).sum()),
            'modern_raw_awards': len(winners), 'modern_groups': len(self.sports),
            'modern_official_awards': int(self.official.sum()),
            'reconciled_cells': int(np.sum(raw_by_country != self.official)),
            'fallback_cells': int(np.sum((self.official > 0) & (raw_by_country == 0))),
            'program_max_year': int(max(k for k in p.columns if k.isdigit())),
            'paris_named_nocs': len(self.roster[2024]),
            'paris_events': int(self.program[2024].sum()),
            'paris_official_gold_all': int(m[m.Year.eq(2024)].Gold.sum()),
            'paris_official_total_all': int(m[m.Year.eq(2024)].Total.sum()),
        }

    def mask(self, roster):
        return np.array([c in roster for c in self.nocs])

    def never(self, year):
        return np.array([self.first.get(c, 9999) >= year for c in self.nocs])

    def lagged_program(self, year):
        return self.program[year - 4].copy()

    def host_ratios(self, year):
        ratios = []
        for y in MODERN[2:]:
            if y >= year:
                break
            cy = self.index[self.host[y]]
            t = self.yindex[y]
            i = np.arange(max(0, t - 3), t)
            sums = self.official[i].sum(axis=(1, 2))
            prior = np.average(self.official[i, cy].sum(axis=1) / sums,
                               weights=0.65 ** (t - i - 1))
            actual = self.official[t, cy].sum() / self.official[t].sum()
            if prior > 0 and actual > 0:
                ratios.append((y, float(actual / prior)))
        return ratios

    def host_factor(self, year):
        logs = [np.log(ratio) for _, ratio in self.host_ratios(year)]
        return float(np.exp(np.median(logs) * len(logs) / (len(logs) + 2))) if logs else 1.0

    def forecast(self, year, roster, program, novice_scale=1.0, host=True, future_host=True,
                 recency=RECENCY, blend=NATIONAL_BLEND):
        t = self.yindex.get(year, len(MODERN))
        mask = self.mask(roster)
        i = np.arange(t)
        d = recency ** (t - i - 1)
        history = self.medals[:t].copy()
        factor = self.host_factor(year) if host else 1.0
        for j, y in enumerate(MODERN[:t]):
            history[j, :, self.index[self.host[y]], :] /= factor
        # A lagged entry profile preserves participation signals for zero medal cells.
        entry = np.einsum('y,ysc->sc', d, self.entries[:t])
        size = np.einsum('y,yc->c', d, self.athletes[:t])
        general = np.sqrt(size + 1) * mask
        general /= general.sum()
        pooled = np.einsum('y,ysck->ck', d, history) * mask[:, None]
        pooled += 5 * general[:, None]
        pooled /= pooled.sum(axis=0)
        weighted = np.einsum('y,ysck->sck', d, history)
        q = np.zeros_like(weighted)
        for s in range(len(self.sports)):
            if weighted[s, mask, :].sum() == 0:
                q[s] = pooled
                continue
            pot = np.sqrt(entry[s]) * mask
            prior = 0.97 * pot / pot.sum() + 0.03 * general if pot.sum() else general
            q[s] = weighted[s] + PRIOR_MASS * (0.8 * prior[:, None] + 0.2 * pooled)
            q[s] *= mask[:, None]
            # Same-sport total strength provides a small prior for medal color.
            q[s] += 0.15 * q[s].mean(axis=1, keepdims=True)
        never = self.never(year)
        q[:, never, :] *= novice_scale
        credited = mask & ~never
        if blend and credited.any():
            reference = pooled[credited] / pooled[credited].sum(axis=0)
            mass = q[:, credited, :].sum(axis=1, keepdims=True)
            q[:, credited, :] = (1 - blend) * q[:, credited, :] + blend * mass * reference
        if host and future_host:
            q[:, self.index[self.host[year]], :] *= factor
        q /= q.sum(axis=1, keepdims=True)
        events = program.reindex(self.sports, fill_value=0).to_numpy(dtype=int)
        supply = np.column_stack([events, events, events * (1 + np.isin(self.sports, list(DOUBLE_BRONZE)))])
        return q, supply, factor


def expectation(q, supply):
    return np.einsum('sck,sk->ck', q, supply)


def simulate(q, supply, sports, sigma, n, seed, detailed=False):
    rng = np.random.default_rng(seed)
    nocs = q.shape[1]
    output = np.zeros((n, nocs, 3), dtype=np.int16)
    details = np.zeros((n, len(sports), nocs), dtype=np.int16) if detailed else None
    shock = np.exp(sigma * rng.standard_normal((n, nocs)))
    ix = np.arange(n)
    for s, sport in enumerate(sports):
        if supply[s, 0] == 0:
            continue
        if sport in TEAM_SPORTS:
            sport_result = np.zeros_like(output)
            for _ in range(supply[s, 0]):
                eligible = shock.copy()
                for k in range(3):
                    weights = eligible * q[s, :, k]
                    cumulative = weights.cumsum(axis=1)
                    choice = np.sum(cumulative <= rng.random((n, 1)) * cumulative[:, -1:], axis=1)
                    sport_result[ix, choice, k] += 1
                    eligible[ix, choice] = 0
            output += sport_result
            if detailed:
                details[:, s] = sport_result.sum(axis=2)
        else:
            for k in range(3):
                weights = shock * q[s, :, k]
                weights /= weights.sum(axis=1, keepdims=True)
                sampled = rng.multinomial(int(supply[s, k]), weights)
                output[:, :, k] += sampled
                if detailed:
                    details[:, s] += sampled
    assert (output.sum(axis=1) == supply.sum(axis=0)).all()
    return output, details


def observables(x):
    return x[..., 0], x.sum(axis=-1)


def intervals(x):
    return np.quantile(x, [0.05, 0.95], axis=0, method='inverted_cdf').astype(int)


def metrics(mean, target, mask, simulations=None):
    out = {}
    for label, forecast, actual in zip(['gold', 'total'], observables(mean), observables(target)):
        error = forecast[mask] - actual[mask]
        out[f'{label}_mae'] = float(np.abs(error).mean())
        out[f'{label}_rmse'] = float(np.sqrt(np.mean(error ** 2)))
    if simulations is not None:
        for label, draws, actual in zip(['gold', 'total'], observables(simulations), observables(target)):
            lo, hi = intervals(draws)
            inside = (actual >= lo) & (actual <= hi)
            for key, pool in [('all', mask), ('major', mask & (target.sum(axis=1) >= 10))]:
                out[f'{label}_coverage_{key}'] = float(np.mean(inside[pool]))
                out[f'{label}_width_{key}'] = float(np.mean((hi - lo)[pool]))
    return out


def first_metrics(data, year, roster, draws):
    fresh = data.mask(roster) & data.never(year)
    result = draws[:, fresh].sum(axis=2) > 0
    counts = result.sum(axis=1)
    actual = data.official[data.yindex[year]].sum(axis=1) > 0
    pm = result.mean(axis=0)
    return {'n': int(fresh.sum()), 'mean': float(counts.mean()), 'actual': int(actual[fresh].sum()),
            'new_outside_roster': int((actual & data.never(year) & ~data.mask(roster)).sum()),
            'brier': float(np.square(pm - actual[fresh]).mean()),
            'interval': intervals(counts).tolist()}


def calibrate_novices(data, years):
    # Fit a scalar with bisection on the mean of the Poisson rare-winner
    # approximation. Each historical fit sees only information before its target.
    if not years:
        return 1.0
    train = []
    for year in years:
        roster = data.roster[year - 4]
        fresh = data.mask(roster) & data.never(year)
        target = (data.official[data.yindex[year], fresh].sum(axis=1) > 0).sum()
        q, supply, _ = data.forecast(year, roster, data.lagged_program(year))
        train.append((q, supply, data.never(year), fresh, target))
    observed = sum(item[-1] for item in train)
    lo, hi = 0.05, 20.0
    for _ in range(24):
        middle = (lo + hi) / 2
        estimate = 0.0
        for q, supply, never, fresh, _ in train:
            scaled = q.copy()
            scaled[:, never, :] *= middle
            scaled /= scaled.sum(axis=1, keepdims=True)
            expected = expectation(scaled, supply).sum(axis=1)
            estimate += (-np.expm1(-expected[fresh])).sum()
        if estimate < observed:
            lo = middle
        else:
            hi = middle
    return float((lo + hi) / 2)


def backtest(data):
    results = []
    sigma_history = {s: [] for s in [0.0, 0.12, 0.24, 0.36, 0.48]}
    for b, year in enumerate(TEST):
        t = data.yindex[year]
        roster = data.roster[year - 4]
        union = data.mask(roster | data.roster[year])
        target = data.official[t]
        baseline = data.official[t - 1].copy()
        scale = calibrate_novices(data, TEST[:b])
        q, supply, factor = data.forecast(year, roster, data.lagged_program(year), scale)
        nohost, _, _ = data.forecast(year, roster, data.lagged_program(year), scale, host=False)
        oracle, oracle_supply, _ = data.forecast(year, data.roster[year], data.program[year], scale)
        prior = np.average(data.official[max(0, t - 4):t], axis=0,
                           weights=0.65 ** np.arange(min(4, t) - 1, -1, -1))
        prior *= data.mask(roster)[:, None]
        prior *= supply.sum(axis=0) / prior.sum(axis=0)
        selected = choose_sigma(sigma_history)
        saved = None
        candidates = sigma_history if year in CALIBRATION else {selected: []}
        for s, history in candidates.items():
            draws, _ = simulate(q, supply, data.sports, s, 900, 15000 + year)
            score = metrics(draws.mean(axis=0), target, union, draws)
            if year in CALIBRATION:
                history.append(prediction_interval_score(draws, target, union))
            if s == selected:
                saved = draws
                selected_metrics = score
        results.append({'year': year, 'n': int(union.sum()), 'host_factor': factor,
                        'novice_scale': scale, 'sigma': selected, 'model': selected_metrics,
                        'persistence': metrics(baseline, target, union),
                        'weighted_noc': metrics(prior, target, union),
                        'no_host': metrics(simulate(nohost, supply, data.sports, selected, 900, 15000 + year)[0].mean(axis=0),
                                           target, union),
                        'actual_inputs': metrics(simulate(oracle, oracle_supply, data.sports, selected, 900, 15000 + year)[0].mean(axis=0),
                                                 target, union),
                        'first': first_metrics(data, year, roster, saved)})
    return results, choose_sigma(sigma_history), sigma_history


def choose_sigma(history):
    return min(history, key=lambda s: np.mean(history[s])) if history[0.0] else 0.24


def prediction_interval_score(draws, target, mask):
    major = mask & (target.sum(axis=1) >= 10)
    scores = []
    for samples, actual in zip(observables(draws), observables(target)):
        lo, hi = intervals(samples[:, major])
        values = actual[major]
        penalties = 20 * (np.maximum(lo - values, 0) + np.maximum(values - hi, 0))
        scores.append(float((hi - lo + penalties).mean() / (1 + values.mean())))
    return float(np.mean(scores))


def rank_table(data, roster, draws):
    g, total = observables(draws)
    gl, gh = intervals(g)
    tl, th = intervals(total)
    g_mean, t_mean = g.mean(axis=0), total.mean(axis=0)
    old = data.official[-1]
    old_total = old.sum(axis=1)
    return pd.DataFrame([
        {'NOC': c, 'Country': data.names.get(c, c), 'Gold_2024': int(old[i, 0]),
         'Total_2024': int(old_total[i]), 'Gold_mean': g_mean[i], 'Gold_low90': gl[i],
         'Gold_high90': gh[i], 'Total_mean': t_mean[i], 'Total_low90': tl[i],
         'Total_high90': th[i], 'P_gold_up': (g[:, i] > old[i, 0]).mean(),
         'P_gold_down': (g[:, i] < old[i, 0]).mean(),
         'P_total_up': (total[:, i] > old_total[i]).mean(),
         'P_total_down': (total[:, i] < old_total[i]).mean(),
         'P_any_medal': (total[:, i] > 0).mean(), 'Never_medaled': bool(data.never(2028)[i])}
        for i, c in enumerate(data.nocs) if c in roster
    ]).sort_values(['Gold_mean', 'Total_mean', 'NOC'], ascending=[False, False, True]).reset_index(drop=True)


def coach_case(data, country, sport, before, after):
    disciplines = {'Volleyball': ['Volleyball'], 'Gymnastics': ['Gymnastics', 'Artistic Gymnastics']}
    athlete = data.all_athletes
    participants = athlete[athlete.Sport.isin(disciplines[sport]) & athlete.Sex.eq('F')]
    rows = participants[participants.Medal.isin(COLORS)].drop_duplicates(['Year', 'NOC', 'Event', 'Medal', 'Team'])
    years = sorted(set(before + [after] + MODERN))
    counts = rows.groupby(['NOC', 'Year']).size().unstack(fill_value=0).reindex(columns=years, fill_value=0)
    counts = counts.reindex(sorted(set(counts.index) | set(participants.NOC)), fill_value=0)
    exposure = rows.groupby('Year').size().reindex(years, fill_value=0)
    rates = counts.div(exposure, axis=1)
    outcomes = counts.loc[country]
    pre_rate = float(rates.loc[country, before].mean())
    expected = pre_rate * float(exposure[after])
    peers = rates.index.intersection(data.roster[before[-1]] & data.roster[after]).difference([country])
    peers = [c for c in peers if set(before + [after]) <= set(participants[participants.NOC.eq(c)].Year)]
    changes = (rates.loc[peers, after] - rates.loc[peers, before].mean(axis=1)) * exposure[after]
    excess = float(outcomes[after] - expected)
    return {'country': country, 'sport': sport, 'before': before, 'after': after,
            'pre': outcomes[before].astype(int).tolist(), 'actual': int(outcomes[after]),
            'expected': expected, 'excess': excess, 'peers': len(peers),
            'p_upper': float((1 + (changes >= excess - 1e-10).sum()) / (1 + len(peers))),
            'peer_median': float(changes.median()),
            'peer_adjusted': excess - float(changes.median()),
            'exposure_before': [int(exposure[y]) for y in before], 'exposure_after': int(exposure[after]),
            'recent_series': {str(y): int(outcomes[y]) for y in years}}


def recommendations(data, q, supply, sigma):
    selected = {'IND': 'Shooting', 'MEX': 'Diving', 'BRA': 'Gymnastics'}
    result = []
    rng = np.random.default_rng(1721)
    shock = np.exp(sigma * rng.standard_normal((10000, len(data.nocs))))
    for country, sport in selected.items():
        s, c = data.sindex[sport], data.index[country]
        weights = shock[:, :, None] * q[s][None, :, :]
        probability = weights[:, c, :] / weights.sum(axis=1)
        base = (probability * supply[s]).sum(axis=1).mean()
        p_base = 1 - np.prod((1 - probability) ** supply[s], axis=1).mean()
        events = int(supply[s, 0])
        lifts = []
        for rho in [1.10, 1.25, 1.50]:
            p = rho * probability / (1 + (rho - 1) * probability)
            lifts.append({'multiplier': rho, 'added': float((p * supply[s]).sum(axis=1).mean() - base),
                          'p_base': float(p_base), 'p_with': float(1 - np.prod((1 - p) ** supply[s], axis=1).mean())})
        result.append({'country': country, 'sport': sport, 'events': events, 'base': float(base), 'lifts': lifts})
    return result


def write_results():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = OlympicData()
    scores, sigma, sigma_grid = backtest(data)
    roster = data.roster[2024]
    scale = calibrate_novices(data, TEST)
    reference = data.program[2024].copy()
    proposed = reference.copy()
    proposed.loc[NEW_SPORTS] = 2
    proposed.loc['Breaking'] = 0
    shifted = reference.copy()
    shifted.loc['Swimming'] -= 2
    shifted.loc['Athletics'] += 2
    q, supply, factor = data.forecast(2028, roster, reference, scale)
    draws, details = simulate(q, supply, data.sports, sigma, 10000, 202512, detailed=True)
    main = rank_table(data, roster, draws)
    main.to_csv(OUTPUT / 'medal_table_2028.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    fresh = main[main.Never_medaled].sort_values('P_any_medal', ascending=False)
    fresh.to_csv(OUTPUT / 'first_medal_odds.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    novice = (draws[:, data.mask(roster) & data.never(2028)].sum(axis=2) > 0).sum(axis=1)
    scenario_rows = []
    scenario_first = {}
    scenario_deltas = []
    for name, scenario_roster, program, use_host in [
        ('LA scenario', roster, reference, True), ('Expanded programme', roster, proposed, True),
        ('Swimming to athletics', roster, shifted, True), ('No host effect', roster, reference, False),
        ('Russia and Belarus return', roster | {'RUS', 'BLR'}, reference, True),
    ]:
        qs, ns, hf = data.forecast(2028, scenario_roster, program, scale, future_host=use_host)
        scenario_draws = draws if name == 'LA scenario' else simulate(qs, ns, data.sports, sigma, 5000, 202512)[0]
        table = rank_table(data, scenario_roster, scenario_draws)
        first_mask = data.mask(scenario_roster) & data.never(2028)
        first_counts = (scenario_draws[:, first_mask].sum(axis=2) > 0).sum(axis=1)
        scenario_first[name] = {'mean': float(first_counts.mean()),
                                'interval': intervals(first_counts).tolist()}
        delta = expectation(qs, ns) - expectation(q, supply)
        for row in table.itertuples():
            scenario_rows.append({'scenario': name, 'events': int(ns[:, 0].sum()), 'host_factor': hf if use_host else 1.0,
                                  'NOC': row.NOC, 'gold': row.Gold_mean, 'total': row.Total_mean,
                                  'gold_odds_up': row.P_gold_up, 'total_odds_up': row.P_total_up})
            i = data.index[row.NOC]
            scenario_deltas.append({'scenario': name, 'NOC': row.NOC, 'gold_change': delta[i, 0],
                                    'total_change': delta[i].sum()})
    pd.DataFrame(scenario_rows).to_csv(OUTPUT / 'scenario_forecasts.csv', index=False, float_format='%.4f')
    pd.DataFrame(scenario_deltas).to_csv(OUTPUT / 'scenario_expected_delta.csv', index=False, float_format='%.4f')

    by_sport = details.mean(axis=0)
    sport_rows = []
    portfolio = []
    for c in sorted(roster):
        i = data.index[c]
        totals = by_sport[:, i]
        shares = totals / totals.sum() if totals.sum() else totals
        top = int(np.argmax(shares))
        rest = details[:, :, i].sum(axis=1) - details[:, top, i]
        portfolio.append({'NOC': c, 'top': data.sports[top], 'top_share': float(shares[top]),
                          'effective_sports': float(1 / max(np.square(shares).sum(), 1e-10)),
                          'total': float(totals.sum()), 'outside_top': float(rest.mean()),
                          'p_no_medal_outside_top': float((rest == 0).mean())})
        for j, s in enumerate(data.sports):
            if supply[j, 0] > 0:
                sport_rows.append({'NOC': c, 'sport': s, 'events': int(supply[j, 0]),
                                   'expected': totals[j], 'share': shares[j],
                                   'gold_at_central_strength': q[j, i, 0] * supply[j, 0],
                                   'athlete_2024_events': int(data.entries[-1, j, i]),
                                   'estimated_2024_awards': data.medals[-1, j, i].sum()})
    pd.DataFrame(sport_rows).to_csv(OUTPUT / 'sport_medal_forecasts.csv', index=False, float_format='%.4f')
    pd.DataFrame(portfolio).to_csv(OUTPUT / 'portfolio_risk.csv', index=False, float_format='%.4f')

    cases = [coach_case(data, 'USA', 'Volleyball', [1996, 2000, 2004], 2008),
             coach_case(data, 'CHN', 'Volleyball', [2004, 2008, 2012], 2016),
             coach_case(data, 'ROU', 'Gymnastics', [1968, 1972], 1976),
             coach_case(data, 'USA', 'Gymnastics', [1992, 1996], 2000)]
    result = {'audit': data.audit, 'backtests': scores, 'sigma': sigma, 'sigma_grid': sigma_grid,
              'calibration_editions': CALIBRATION, 'recency': RECENCY, 'national_blend': NATIONAL_BLEND,
              'novice_scale': scale, 'host_factor': factor, 'host_ratios': data.host_ratios(2028),
              'program': {s: int(n) for s, n in reference.items() if n > 0}, 'scenario_first': scenario_first,
              'supply': dict(zip(COLORS, map(int, supply.sum(axis=0)))),
              'first': {'n': len(fresh), 'mean': float(novice.mean()), 'median': int(np.median(novice)),
                        'interval': intervals(novice).tolist(),
                        'distribution': {str(k): float((novice == k).mean()) for k in range(int(novice.max()) + 1)}},
              'coach_cases': cases, 'coach_options': recommendations(data, q, supply, sigma)}
    (OUTPUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['audit', 'host_factor', 'sigma', 'novice_scale', 'supply',
                                          'first', 'coach_cases', 'coach_options']}, indent=2))
    print(main.head(12).to_string(index=False))
    print(fresh[['NOC', 'Country', 'P_any_medal']].head(10).to_string(index=False))


if __name__ == '__main__':
    write_results()
