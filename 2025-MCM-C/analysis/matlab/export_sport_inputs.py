from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from olympic_model import COLORS, MODERN, ROOT, OlympicData


def main():
    data = OlympicData()
    out = ROOT / 'output' / 'data_analysis'
    out.mkdir(parents=True, exist_ok=True)
    t, s, c = np.where((data.medals.sum(axis=3) > 0) | (data.entries > 0))
    sports = pd.DataFrame({
        'Year': np.array(MODERN)[t], 'Sport': np.array(data.sports)[s], 'NOC': np.array(data.nocs)[c],
        'EventEntries': data.entries[t, s, c].astype(int),
    })
    sports[COLORS] = data.medals[t, s, c, :]
    sports.to_csv(out / 'sport_history_1992_2024.csv', index=False, encoding='utf-8-sig', float_format='%.10g')
    programme = data.program.rename_axis('Sport').reset_index()
    programme.to_csv(out / 'sport_programmes_1992_2024.csv', index=False, encoding='utf-8-sig')
    names = pd.DataFrame({'NOC': data.nocs, 'FirstYear': [data.first.get(c) for c in data.nocs]})
    names.to_csv(out / 'noc_first_medal_year.csv', index=False, encoding='utf-8-sig', float_format='%.0f')
    print(f'Exported {len(sports)} sport-by-delegation rows and {len(programme)} sport groups.')


if __name__ == '__main__':
    main()
