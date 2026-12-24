"""The model: predict the yes share of a Swiss federal vote and its chance of passing.

1. National model   ridge regression on vote type, party recommendations and parliament
2. Poll model       linear regression that combines (1) with the SRG and LeeWas polls
3. Canton model     spreads the national forecast over 26 cantons and simulates the
                    double majority (people and cantons)

All shares are in percent. See README.md for the formulas.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

DATA = Path(__file__).parent / 'data'
FIRST_YEAR = 1971       # women could vote from this year on; earlier votes are not used
FIRST_POLL_YEAR = 2008
POLLSTERS = ['srg', 'leewas']
COV_YEARS = 25          # cantonal errors are estimated on this many recent years
N_SIM = 10_000

PARTIES = ['svp', 'sps', 'fdp', 'mitte', 'glp', 'gps']
ASSOCIATIONS = ['sgb', 'sgv', 'eco', 'sbv']  # unions, trades, economiesuisse, farmers
CANTONS = ['zh', 'be', 'lu', 'ur', 'sz', 'ow', 'nw', 'gl', 'zg', 'fr', 'so', 'bs', 'bl',
           'sh', 'ar', 'ai', 'sg', 'gr', 'ag', 'tg', 'ti', 'vd', 'vs', 'ne', 'ge', 'ju']
HALF_CANTONS = {'ow', 'nw', 'bs', 'bl', 'ar', 'ai'}
CANTON_VOTES = np.array([0.5 if c in HALF_CANTONS else 1.0 for c in CANTONS])  # sum 23
CANTON_YES = [f'yes_{c}' for c in CANTONS]
CANTON_WEIGHT = [f'weight_{c}' for c in CANTONS]

TYPE = ['mandatory', 'optional', 'initiative', 'counter']
MAIN = TYPE + ['camp', 'council', 'nr_yes', 'camp_x_optional', 'camp_x_initiative', 'camp_x_counter']
EARLY = TYPE + ['council', 'nr_yes', 'sr_yes']  # before the parties have decided
CANTONAL = EARLY + ['camp'] + PARTIES + ASSOCIATIONS + MAIN[-3:]


# ---------------------------------------------------------------- data

def load():
    """One row per vote: features, polls, and results where the vote has taken place."""
    raw = pd.read_csv(DATA / 'votes.csv', dtype={'anr': str})
    d = pd.DataFrame({'anr': raw.anr, 'date': pd.to_datetime(raw.datum, format='%d.%m.%Y'),
                      'title': raw.titel_kurz_e.fillna(raw.titel_kurz_d), 'yes': raw['volkja-proz']})
    d['year'] = d.date.dt.year

    form = raw.rechtsform
    d['mandatory'], d['optional'], d['initiative'] = [(form == k).astype(float) for k in (1, 2, 3)]
    d['counter'] = form.isin([4, 5]).astype(float)       # counter-proposal, tie-break question
    d['double_majority'] = form.isin([1, 3, 4])

    # Recommendations: +1 yes, -1 no, 0 anything else (neutral, unknown, party did not exist)
    def recommendation(column):
        return raw[column].map({1: 1.0, 2: -1.0}).fillna(0.0)
    d['council'] = recommendation('br-pos')              # Federal Council
    for p in PARTIES + ASSOCIATIONS:
        d[p] = recommendation(f'p-{p}')
    d['mitte'] = d.mitte.where(raw['p-mitte'].isin([1, 2]), recommendation('p-cvp'))  # CVP until 2020

    # Yes share in the National Council and Council of States; 75/25/50 if only the position is known
    position = raw['nr-pos'].map({1: 75.0, 2: 25.0}).fillna(50.0)
    d['nr_yes'] = (100 * raw.nrja / (raw.nrja + raw.nrnein)).fillna(position)
    d['sr_yes'] = (100 * raw.srja / (raw.srja + raw.srnein)).fillna(d.nr_yes)

    # Yes camp: voter share of the parties recommending yes, among those recommending yes or no
    d['camp'] = 100 * raw['ja-lager'] / (raw['ja-lager'] + raw['nein-lager'])
    for t in ('optional', 'initiative', 'counter'):
        d[f'camp_x_{t}'] = (d.camp - 50) * d[t]

    # Polls: yes among the decided, in the latest wave, and its change since the first wave
    polls = pd.read_csv(DATA / 'polls.csv', dtype={'anr': str}).sort_values('wave')
    polls['share'] = 100 * polls.yes / (polls.yes + polls.no)
    for p in POLLSTERS:
        waves = polls[polls.pollster == p]
        last = waves.groupby('anr').share.last().reindex(d.anr).to_numpy()
        first = waves[waves.wave == 1].set_index('anr').share.reindex(d.anr).to_numpy()
        d[p], d[f'{p}_trend'] = last, np.nan_to_num(last - first)
    d['poll_mean'] = d[POLLSTERS].mean(axis=1)

    # Cantons: yes share, and weight = share of the valid votes at the previous ballot day
    d[CANTON_YES] = raw[[f'{c}-japroz' for c in CANTONS]].to_numpy()
    valid = raw[[f'{c}-gultig' for c in CANTONS]].groupby(d.date).max().sort_index().shift(1).ffill()
    d[CANTON_WEIGHT] = valid.div(valid.sum(axis=1, skipna=False), axis=0).reindex(d.date).to_numpy()
    return d


# ---------------------------------------------------------------- 1. national model

def fit_ridge(train, features, target='yes', alpha=1.0):
    return Ridge(alpha=alpha).fit(train[features].to_numpy(), train[target])


def national(train, votes, features=MAIN):
    return fit_ridge(train, features).predict(votes[features].to_numpy())


def national_past(train, first_year):
    """Honest predictions for past votes: each year is predicted from earlier years only."""
    out = pd.Series(np.nan, train.index)
    for year in range(first_year, train.year.max() + 1):
        now = train.year == year
        if now.any():
            out[now] = national(train[train.year < year], train[now])
    return out


# ---------------------------------------------------------------- 2. poll model

def poll_features(vote):
    """Both pollsters if both have polled the vote, otherwise the one that has, with its trend."""
    polled = [p for p in POLLSTERS if pd.notna(vote[p])]
    if len(polled) == 1:
        polled.append(f'{polled[0]}_trend')
    return ['national'] + polled + ['initiative'] if polled else None


def fit_polls(train, features):
    """Returns the regression and the standard deviation of its forecast error."""
    t = train.dropna(subset=features)
    errors = []
    for day in t.date.unique():                          # leave one ballot day out
        rest, held_out = t[t.date != day], t[t.date == day]
        errors.extend(held_out.yes - LinearRegression().fit(rest[features], rest.yes).predict(held_out[features]))
    return LinearRegression().fit(t[features], t.yes), np.sqrt(np.mean(np.square(errors)))


# ---------------------------------------------------------------- 3. canton model

def canton_gaps(train, votes, features=CANTONAL):
    """Predicted canton yes share minus national yes share, one ridge regression per canton."""
    train = train[train[CANTON_WEIGHT].notna().all(axis=1)]
    gaps = []
    for column in CANTON_YES:
        t = train[train[column].notna()]
        t = t.assign(gap=t[column] - t.yes)
        gaps.append(fit_ridge(t, features, 'gap', alpha=5.0).predict(votes[features].to_numpy()))
    return np.column_stack(gaps)


def canton_covariance(train):
    """26 x 26 covariance of the cantonal errors made when predicting each past year."""
    start = train.year.max() - COV_YEARS
    base = national_past(train, start)
    errors = []
    for year in range(start, train.year.max() + 1):
        now = train[(train.year == year) & train[CANTON_WEIGHT].notna().all(axis=1)]
        if len(now):
            predicted = base[now.index].to_numpy()[:, None] + canton_gaps(train[train.year < year], now)
            errors.append(now[CANTON_YES].to_numpy() - predicted)
    errors = np.vstack(errors)
    return np.cov(errors[~np.isnan(errors).any(axis=1)].T)


def with_national_sd(cov, weight, sd):
    """Replace the national part of the covariance: polls inform the national error only."""
    var = weight @ cov @ weight
    loading = cov @ weight / var
    return cov + (sd ** 2 - var) * np.outer(loading, loading)


def simulate(mean, cov, weight, double_majority, rng):
    """Draw canton results and count how often the vote passes."""
    noise = rng.standard_normal((N_SIM, 26)) @ np.linalg.cholesky(cov + 1e-6 * np.eye(26)).T
    cantons = np.clip(mean + noise, 0.5, 99.5)
    people = cantons @ weight
    passed = people > 50
    if double_majority:
        passed &= (cantons > 50) @ CANTON_VOTES > 11.5
    return dict(p_pass=passed.mean(), low=np.percentile(people, 10), high=np.percentile(people, 90))


# ---------------------------------------------------------------- all three steps together

def forecast(train, votes, seed=0):
    """Forecast `votes` using only `train`. Uses polls and party positions where available."""
    train = train[(train.year >= FIRST_YEAR) & train.yes.notna() & train.camp.notna()]
    past = train.assign(national=national_past(train, FIRST_POLL_YEAR))
    cov = canton_covariance(train)
    rng = np.random.default_rng(seed)
    rows = []
    for i in votes.index:
        v = votes.loc[[i]].copy()
        early = v.camp.isna().all()                      # parties have not decided yet
        v['national'] = national(train, v, EARLY if early else MAIN)
        yes = v.national[i]
        polled = poll_features(v.loc[i])
        if polled:
            poll_model, poll_sd = fit_polls(past, polled)
            yes = poll_model.predict(v[polled])[0]

        weight = v[CANTON_WEIGHT].to_numpy(float)[0]
        gaps = canton_gaps(train, v, EARLY if early else CANTONAL)[0]
        cantons = yes + gaps - gaps @ weight             # so that the weighted mean is `yes`
        c = cov * 1.1 if early else cov                  # the early model is slightly less precise
        if polled:
            c = with_national_sd(c, weight, poll_sd)
        rows.append(dict(anr=v.anr[i], date=v.date[i], title=v.title[i], national=v.national[i], yes=yes,
                         **simulate(cantons, c, weight, v.double_majority[i], rng)))
    return pd.DataFrame(rows, index=votes.index)
