from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from olympic_model import COLORS, MODERN, ROOT, SPECIAL, OlympicData


OUT = ROOT / 'output' / 'data_analysis'


def build_panel(data):
    athletes = data.all_athletes
    athletes = athletes[athletes.Year.isin(MODERN) & ~athletes.NOC.isin(SPECIAL)]
    keys = ['Year', 'NOC']
    roster = (athletes.drop_duplicates(keys + ['Name', 'Sex']).groupby(keys).size()
              .rename('Recorded_athletes').reset_index())
    counts = data.medal_source
    counts = counts[counts.Year.isin(MODERN) & ~counts.NOC.isin(SPECIAL)]
    awards = COLORS + ['Total']
    assert counts.Total.eq(counts[COLORS].sum(axis=1)).all()
    panel = roster.merge(counts[keys + awards], on=keys, how='outer',
                         validate='one_to_one', indicator=True)
    unmatched = panel.loc[panel._merge.eq('right_only'), keys]
    if not unmatched.empty:
        raise ValueError(f'Medal rows without participation records: {unmatched.to_dict("records")}')
    panel['Medal_table_record'] = panel.pop('_merge').eq('both')
    panel[awards] = panel[awards].fillna(0).astype(int)
    panel['Host'] = panel.NOC.eq(panel.Year.map(data.host))
    panel['Programme_events'] = panel.Year.map(data.program.sum(axis=0))
    assert panel.Total.eq(panel[COLORS].sum(axis=1)).all()
    assert panel[awards].sum().equals(counts[awards].sum())
    return panel.sort_values(keys).reset_index(drop=True)


def paired_editions(panel, prior_year, later_year):
    first = panel.loc[panel.Year.eq(prior_year), ['NOC', 'Total', 'Gold', 'Recorded_athletes']].rename(
        columns={'Total': 'Previous', 'Gold': 'Previous_gold', 'Recorded_athletes': 'Previous_athletes'}
    )
    later = panel.loc[panel.Year.eq(later_year), ['NOC', 'Total', 'Gold']].rename(
        columns={'Total': 'Next', 'Gold': 'Next_gold'}
    )
    return first.merge(later, on='NOC', how='inner', validate='one_to_one')


def medal_transition(data):
    return (data.assign(Previously_medaled=data.Previous.gt(0), Next_medal=data.Next.gt(0))
            .groupby('Previously_medaled').Next_medal.agg(['sum', 'count', 'mean']))


def draw_figure(bins, transition):
    canvas = Image.new('RGB', (1200, 510), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    fonts = Path('C:/Windows/Fonts')
    bold = fonts / 'msyhbd.ttc'
    regular = fonts / 'msyh.ttc'
    title = ImageFont.truetype(str(bold), 34)
    heading = ImageFont.truetype(str(bold), 24)
    label = ImageFont.truetype(str(regular), 20)
    small = ImageFont.truetype(str(regular), 17)
    ink, muted = '#182639', '#49596c'
    draw.text((38, 24), '巴黎奖牌分布与东京成绩的延续性', font=title, fill=ink)
    draw.text((40, 88), '巴黎总奖牌数分布', font=heading, fill=ink)
    draw.text((655, 88), '两届均参赛的代表团', font=heading, fill=ink)

    ymax, ground = 151, 391
    for value in [0, 30, 60, 90, 120]:
        y = ground - (ground - ymax) * value / 120
        draw.line((82, y, 570, y), fill='#dfe6ed', width=1)
        draw.text((73, y), str(value), font=small, fill=muted, anchor='rm')
    for i, (name, count) in enumerate(bins.items()):
        x = 130 + i * 97
        top = ground - (ground - ymax) * count / 120
        draw.rectangle((x - 26, top, x + 26, ground - 1), fill='#285f85' if name == '0' else '#7ea9bf')
        draw.text((x, top - 6), str(count), font=label, fill=ink, anchor='mb')
        draw.text((x, ground + 13), name, font=label, fill=muted, anchor='mt')
    draw.text((42, 126), '代表团数', font=small, fill=muted)
    draw.text((327, 432), '总奖牌数（枚）', font=small, fill=muted, anchor='mt')
    draw.text((655, 126), '按东京是否获奖分组，比较巴黎获奖比例', font=small, fill=muted)
    for i, (was_medalist, row) in enumerate(transition.iterrows()):
        y = 183 + 109 * i
        draw.text((655, y), '东京已获奖' if was_medalist else '东京零奖牌', font=label, fill=ink)
        probability = row['mean']
        draw.rounded_rectangle((655, y + 38, 1075, y + 66), radius=4, fill='#e4ebf1')
        draw.rounded_rectangle((655, y + 38, 655 + 420 * probability, y + 66), radius=4, fill='#285f85')
        draw.text((1093, y + 52), f'{probability:.1%}', font=label, fill=ink, anchor='lm')
        draw.text((655, y + 75), f'{int(row["sum"])} / {int(row["count"])} 个代表团', font=small, fill=muted)
    draw.line((40, 459, 1160, 459), fill='#dfe6ed', width=1)
    draw.text((40, 476), '数据来源：COMAP 2025 MCM C 题运动员表与奖牌表。巴黎统计范围为 204 个常规代表团。',
              font=small, fill=muted)
    canvas.save(OUT / 'paris_medal_distribution.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = OlympicData()
    panel = build_panel(data)
    panel.to_csv(OUT / 'delegation_edition_1992_2024.csv', index=False, encoding='utf-8-sig')
    paris = panel[panel.Year.eq(2024)]
    bins = pd.cut(paris.Total, [-1, 0, 4, 9, 29, float('inf')],
                  labels=['0', '1–4', '5–9', '10–29', '30+']).value_counts(sort=False)
    editions = {y: paired_editions(panel, y - 4, y) for y in MODERN[1:]}
    latest = editions[2024]
    paired = pd.concat(editions.values(), ignore_index=True)
    transition = medal_transition(latest)
    draw_figure(bins, transition)

    summary = panel.groupby('Year').agg(
        delegations=('NOC', 'size'), medalists=('Medal_table_record', 'sum'),
        gold=('Gold', 'sum'), medals=('Total', 'sum'), events=('Programme_events', 'first'),
    )
    summary['zero_rate'] = 1 - summary.medalists / summary.delegations
    print(f'Panel rows: {len(panel)}')
    print(summary.round(4).to_string())
    print(f'Paris medal distribution: {bins.to_dict()}')
    for award in ['Gold', 'Total']:
        print(f'Paris {award}: zero={paris[award].eq(0).sum()}, median={paris[award].median()}, '
              f'top ten={paris[award].nlargest(10).sum()}, all={paris[award].sum()}')
    print('2020–2024 medal transition\n', transition.to_string())
    print('All adjacent editions\n', medal_transition(paired).to_string())
    rank_correlation = pd.DataFrame.from_dict({
        y: {'Total': rows.Previous.rank().corr(rows.Next.rank()),
            'Gold': rows.Previous_gold.rank().corr(rows.Next_gold.rank())}
        for y, rows in editions.items()
    }, orient='index')
    print('Spearman correlations by target edition\n', rank_correlation.round(3).to_string())
    print('Median Spearman correlations', rank_correlation.median().round(3).to_dict())
    print(paris[paris.NOC.isin(['BAN', 'CPV', 'USA', 'CHN'])].to_string(index=False))
    print('Paris size groups')
    size = pd.cut(paris.Recorded_athletes, [0, 10, 50, float('inf')], labels=['1–10', '11–50', '51+'])
    print(paris.assign(Size=size).groupby('Size', observed=True).Total.agg(['size', 'median', 'mean']).to_string())
    without_previous_medal = paired[paired.Previous.eq(0)]
    size = pd.cut(without_previous_medal.Previous_athletes, [0, 10, 50, float('inf')],
                  labels=['1–10', '11–50', '51+'])
    print('Next edition podium rates among previously unmedaled participants')
    print(without_previous_medal.assign(Size=size, Podium=without_previous_medal.Next.gt(0))
          .groupby('Size', observed=True).Podium.agg(['size', 'sum', 'mean']).to_string())
    first_year = paris.NOC.map(data.first)
    print('Paris first podiums:', paris.loc[first_year.eq(2024), 'NOC'].to_list())
    print('Paris delegations that have never medaled:', first_year.isna().sum())


if __name__ == '__main__':
    main()
