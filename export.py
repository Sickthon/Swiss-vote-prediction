"""Fit the model on all votes and write the fitted numbers into the website (docs/index.html).

Usage: python export.py              updates docs/index.html
       python export.py model.json   writes the numbers to a file instead
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from model import CANTON_VOTES, CANTON_WEIGHT, CANTONS, EARLY_INFLATION, N_SIM, fit, load

PAGE = Path(__file__).parent / 'docs' / 'index.html'
MODEL_TAG = r'(<script type="application/json" id="model">)(.*?)(</script>)'


def plain(x):
    """Turn numpy values into JSON, with 12 significant digits."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)):
        return [plain(v) for v in x]
    return x if isinstance(x, (str, int)) else float(f'{x:.12g}')


def exported():
    votes = load()
    return plain(fit(votes) | dict(
        canton_names=CANTONS, canton_votes=CANTON_VOTES, early_inflation=EARLY_INFLATION, n_sim=N_SIM,
        weight=votes[CANTON_WEIGHT].iloc[-1].to_numpy()))   # valid votes at the latest ballot day


if __name__ == '__main__':
    text = json.dumps(exported(), separators=(',', ':'))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    else:
        page, n = re.subn(MODEL_TAG, lambda m: m[1] + text + m[3], PAGE.read_text(encoding='utf-8'), flags=re.S)
        assert n == 1, 'model not found in docs/index.html'
        PAGE.write_text(page, encoding='utf-8')
