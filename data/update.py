"""Rebuild data/votes.csv from the official sources.

Usage: python data/update.py

Swissvotes provides everything except the cantonal results of the most recent votes;
those are filled in from the Federal Statistical Office. Polls (data/polls.csv) are
entered by hand.
"""
import io
import json
import urllib.request
from pathlib import Path

import pandas as pd

SWISSVOTES = 'https://swissvotes.ch/page/dataset/swissvotes_dataset.csv'
BFS = 'https://ogd-static.voteinfo-app.ch/v1/ogd/sd-t-17-02-{:%Y%m%d}-eidgAbstimmung.json'
CANTONS = ['zh', 'be', 'lu', 'ur', 'sz', 'ow', 'nw', 'gl', 'zg', 'fr', 'so', 'bs', 'bl', 'sh', 'ar', 'ai',
           'sg', 'gr', 'ag', 'tg', 'ti', 'vd', 'vs', 'ne', 'ge', 'ju']  # official canton numbers 1 to 26
PARTIES = ['svp', 'sps', 'fdp', 'mitte', 'cvp', 'glp', 'gps', 'sgb', 'sgv', 'eco', 'sbv']
COLUMNS = (['anr', 'datum', 'titel_kurz_d', 'titel_kurz_e', 'rechtsform', 'volkja-proz', 'br-pos', 'nr-pos',
            'nrja', 'nrnein', 'srja', 'srnein', 'ja-lager', 'nein-lager']
           + [f'p-{p}' for p in PARTIES] + [f'{c}-japroz' for c in CANTONS] + [f'{c}-gultig' for c in CANTONS])


def download(url):
    return urllib.request.urlopen(url, timeout=60).read()


votes = pd.read_csv(io.BytesIO(download(SWISSVOTES)), sep=';', encoding='utf-8-sig',
                    usecols=COLUMNS, na_values='.', dtype={'anr': str})[COLUMNS]
date = pd.to_datetime(votes.datum, format='%d.%m.%Y')
votes, date = votes[date.dt.year >= 1970], date[date.dt.year >= 1970]

missing = votes['volkja-proz'].notna() & votes['zh-japroz'].isna()
for day in date[missing].unique():
    official = {int(v['vorlagenId']): v for v in json.loads(download(BFS.format(day)))['schweiz']['vorlagen']}
    for i in votes.index[missing & (date == day)]:
        vote = official.get(round(float(votes.anr[i]) * 10))      # official id = Swissvotes number x 10
        if vote is None or abs(vote['resultat']['jaStimmenInProzent'] - votes.loc[i, 'volkja-proz']) > 0.5:
            print('no matching official result for vote', votes.anr[i])
            continue
        for k in vote['kantone']:
            c = CANTONS[int(k['geoLevelnummer']) - 1]
            votes.loc[i, f'{c}-japroz'] = round(k['resultat']['jaStimmenInProzent'], 2)
            votes.loc[i, f'{c}-gultig'] = k['resultat']['gueltigeStimmen']

votes.to_csv(Path(__file__).parent / 'votes.csv', index=False)
print(f'{len(votes)} votes, {votes["volkja-proz"].isna().sum()} of them scheduled')
