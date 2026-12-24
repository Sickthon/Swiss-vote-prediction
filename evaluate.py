"""Test the model on the votes from 2020 on: each ballot day is forecast from earlier votes only.

Two versions are tested: with the SRG polls only, and with both pollsters (used by predict.py).

Usage: python evaluate.py
"""
import numpy as np
import pandas as pd

from model import CANTON_VOTES, CANTON_YES, forecast, load

votes = load()
test = votes[(votes.year >= 2020) & votes.yes.notna() & votes.poll_mean.notna()]
srg, both = [], []
for day, today in test.groupby('date'):
    versions = pd.concat([today.assign(leewas=np.nan), today], ignore_index=True)
    f = forecast(votes[votes.date < day], versions)
    srg.append(f[:len(today)])
    both.append(f[len(today):])
srg, both = [pd.concat(f).set_index(test.index) for f in (srg, both)]

print(f'{len(test)} polled votes, {test.date.min():%Y-%m-%d} to {test.date.max():%Y-%m-%d}\n')
print(f'{"":32}  MAE  RMSE  right side of 50%')
for name, p in [('National model, no polls', srg.national), ('Average of the latest polls', test.poll_mean),
                ('Model with SRG polls only', srg.yes), ('Model with SRG and LeeWas polls', both.yes)]:
    error = p - test.yes
    right = ((p > 50) == (test.yes > 50)).sum()
    print(f'{name:32} {error.abs().mean():.2f}  {np.sqrt((error ** 2).mean()):.2f}  {right} of {len(test)}')

cantons_won = (test[CANTON_YES].to_numpy() > 50) @ CANTON_VOTES
passed = (test.yes > 50) & (~test.double_majority | (cantons_won > 11.5))
print(f'\n{"":32} pass or fail right  Brier score  result inside 80% range')
for name, f in [('Model with SRG polls only', srg), ('Model with SRG and LeeWas polls', both)]:
    print(f'{name:32} {((f.p_pass > 0.5) == passed).sum()} of {len(test)}{"":11} {((f.p_pass - passed) ** 2).mean():.3f}'
          f'{"":7} {test.yes.between(f.low, f.high).mean():.0%}')

result = srg.merge(both.drop(columns=['date', 'title', 'national']), on='anr', suffixes=('_srg', '_both'))
result = result.assign(result=test.yes.to_numpy(), passed=passed.to_numpy())
result['date'] = result.date.dt.strftime('%Y-%m-%d')
result.round(2).to_csv('evaluation.csv', index=False)
print('\nPer-vote forecasts written to evaluation.csv')
