"""Check that the website calculates the same forecasts as model.py. Needs Node.js.

Usage: python test_website.py

Runs the JavaScript found in docs/index.html on the votes since 2020 and the scheduled votes,
with both polls, one poll and no polls, and with and without party recommendations.
"""
import json
import re
import subprocess

import numpy as np
import pandas as pd

from export import MODEL_TAG, PAGE, exported
from model import CANTON_WEIGHT, fit, load, predict

page = PAGE.read_text(encoding='utf-8')
website_model = json.loads(re.search(MODEL_TAG, page, re.S)[2])
code = re.search(r'/\* forecast: start \*/(.*?)/\* forecast: end \*/', page, re.S)[1]

votes = load()
fitted = fit(votes)
assert website_model == exported(), 'the website has old numbers: run python export.py'

recent = votes[votes.year >= 2020]
cases = pd.concat([recent, recent.assign(leewas=np.nan), recent.assign(srg=np.nan),
                   recent.assign(srg=np.nan, leewas=np.nan), recent.assign(camp=np.nan)], ignore_index=True)
cases[CANTON_WEIGHT] = website_model['weight']                # the website uses the latest weights
expected = predict(fitted, cases)

inputs = cases.drop(columns=[*CANTON_WEIGHT, 'date']).to_json(orient='records')
run = f'''{code}
const [model, cases] = JSON.parse(require("fs").readFileSync(0));
console.log(JSON.stringify(cases.map(x => forecast(model, x))));'''
result = subprocess.run(['node', '-e', run], input=f'[{json.dumps(website_model)},{inputs}]',
                        capture_output=True, text=True, check=True)
website = pd.DataFrame(json.loads(result.stdout))

for column in ['national', 'yes', 'low', 'high', 'p_pass']:
    difference = (website[column] - expected[column]).abs().max()
    print(f'{column:9} largest difference {difference:.1e}')
    assert difference < 1e-6, column
print(f'The website and model.py agree on all {len(cases)} cases.')
