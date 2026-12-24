"""Test the model on the votes from 2020 on: each ballot day is forecast from earlier votes only.

Usage: python evaluate.py
"""
import numpy as np
import pandas as pd

from model import CANTON_VOTES, CANTON_YES, forecast, load

votes = load()
test = votes[(votes.year >= 2020) & votes.yes.notna() & votes.poll_mean.notna()]
f = pd.concat([forecast(votes[votes.date < day], today) for day, today in test.groupby('date')])

print(f'{len(test)} polled votes, {test.date.min():%Y-%m-%d} to {test.date.max():%Y-%m-%d}\n')
print(f'{"":28}  MAE  RMSE  right side of 50%')
for name, p in [('National model, no polls', f.national), ('Latest polls, averaged', test.poll_mean),
                ('National model + polls', f.yes)]:
    error = p - test.yes
    right = ((p > 50) == (test.yes > 50)).sum()
    print(f'{name:28} {error.abs().mean():.2f}  {np.sqrt((error ** 2).mean()):.2f}  {right} of {len(test)}')

cantons_won = (test[CANTON_YES].to_numpy() > 50) @ CANTON_VOTES
passed = (test.yes > 50) & (~test.double_majority | (cantons_won > 11.5))
print(f'\nPass or fail called correctly: {((f.p_pass > 0.5) == passed).sum()} of {len(test)}')
print(f'Brier score:                   {((f.p_pass - passed) ** 2).mean():.3f}  (always saying 50% gives 0.25)')
print(f'Result inside the 80% range:   {test.yes.between(f.low, f.high).mean():.0%}')

result = f.assign(result=test.yes, passed=passed)
result['date'] = result.date.dt.strftime('%Y-%m-%d')
result.round(2).to_csv('evaluation.csv', index=False)
print('\nPer-vote forecasts written to evaluation.csv')
