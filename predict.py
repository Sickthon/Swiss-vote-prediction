"""Forecast the scheduled votes, i.e. those in data/votes.csv without a result.

Usage: python predict.py
"""
from model import forecast, load

votes = load()
for r in forecast(votes[votes.yes.notna()], votes[votes.yes.isna()]).itertuples():
    print(f'{r.date:%Y-%m-%d}  yes {r.yes:4.1f}%  (80% range {r.low:.0f} to {r.high:.0f})  '
          f'chance of passing {r.p_pass:4.0%}  {r.title}')
