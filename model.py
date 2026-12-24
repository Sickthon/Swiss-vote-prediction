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
EARLY_INFLATION = 1.1   # the forecast before party decisions is slightly less precise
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
POLL_FEATURES = {'both': ['national', 'srg', 'leewas', 'initiative'],
                 'srg': ['national', 'srg', 'srg_trend', 'initiative'],
                 'leewas': ['national', 'leewas', 'leewas_trend', 'initiative']}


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


# ---------------------------------------------------------------- fitting

def fit_ridge(train, features, target='yes', alpha=1.0):
    r = Ridge(alpha=alpha).fit(train[features].to_numpy(), train[target])
    return dict(features=features, coef=r.coef_, intercept=r.intercept_)


def apply(regression, votes):
    return votes[regression['features']].to_numpy(float) @ regression['coef'] + regression['intercept']


def national_past(train, first_year):
    """Honest predictions for past votes: each year is predicted from earlier years only."""
    out = pd.Series(np.nan, train.index)
    for year in range(first_year, train.year.max() + 1):
        now = train.year == year
        if now.any():
            out[now] = apply(fit_ridge(train[train.year < year], MAIN), train[now])
    return out


def fit_polls(train, features):
    """Linear regression on national forecast and polls, and the size of its forecast error."""
    t = train.dropna(subset=features)
    errors = []
    for day in t.date.unique():                          # leave one ballot day out
        rest, held_out = t[t.date != day], t[t.date == day]
        errors.extend(held_out.yes - LinearRegression().fit(rest[features], rest.yes).predict(held_out[features]))
    r = LinearRegression().fit(t[features], t.yes)
    return dict(features=features, coef=r.coef_, intercept=r.intercept_, sd=np.sqrt(np.mean(np.square(errors))))


def fit_cantons(train, features=CANTONAL):
    """One ridge regression per canton for its yes share minus the national yes share."""
    train = train[train[CANTON_WEIGHT].notna().all(axis=1)]
    out = []
    for column in CANTON_YES:
        t = train[train[column].notna()]
        out.append(fit_ridge(t.assign(gap=t[column] - t.yes), features, 'gap', alpha=5.0))
    return out


def canton_gaps(regressions, votes):
    return np.column_stack([apply(r, votes) for r in regressions])


def canton_covariance(train):
    """26 x 26 covariance of the cantonal errors made when predicting each past year."""
    start = train.year.max() - COV_YEARS
    base = national_past(train, start)
    errors = []
    for year in range(start, train.year.max() + 1):
        now = train[(train.year == year) & train[CANTON_WEIGHT].notna().all(axis=1)]
        if len(now):
            gaps = canton_gaps(fit_cantons(train[train.year < year]), now)
            errors.append(now[CANTON_YES].to_numpy() - base[now.index].to_numpy()[:, None] - gaps)
    errors = np.vstack(errors)
    return np.cov(errors[~np.isnan(errors).any(axis=1)].T)


def fit(train):
    """Fit all three steps. The result is everything needed to forecast a vote."""
    train = train[(train.year >= FIRST_YEAR) & train.yes.notna() & train.camp.notna()]
    past = train.assign(national=national_past(train, FIRST_POLL_YEAR))
    return dict(national=fit_ridge(train, MAIN), national_early=fit_ridge(train, EARLY),
                polls={name: fit_polls(past, features) for name, features in POLL_FEATURES.items()},
                cantons=fit_cantons(train), cantons_early=fit_cantons(train, EARLY),
                covariance=canton_covariance(train))


# ---------------------------------------------------------------- forecasting

def draw_noise(seed=7):
    """N_SIM x 26 standard normal draws. A small generator (mulberry32) that JavaScript can
    repeat number for number, so that the website shows the same results as this code."""
    n = 2 * N_SIM * 26
    a = (seed + np.arange(1, n + 1, dtype=np.uint64) * 0x6D2B79F5).astype(np.uint32)
    t = (a ^ (a >> 15)) * (a | 1)
    t = (t + (t ^ (t >> 7)) * (t | 61)) ^ t
    u = (t ^ (t >> 14)) / 2 ** 32                        # uniform on [0, 1)
    return (np.sqrt(-2 * np.log(1 - u[::2])) * np.cos(2 * np.pi * u[1::2])).reshape(N_SIM, 26)


def with_national_sd(cov, weight, sd):
    """Replace the national part of the covariance: polls inform the national error only."""
    var = weight @ cov @ weight
    loading = cov @ weight / var
    return cov + (sd ** 2 - var) * np.outer(loading, loading)


def simulate(mean, cov, weight, double_majority, noise):
    """Draw canton results and count how often the vote passes."""
    cantons = np.clip(mean + noise @ np.linalg.cholesky(cov + 1e-6 * np.eye(26)).T, 0.5, 99.5)
    people = cantons @ weight
    passed = people > 50
    if double_majority:
        passed &= (cantons > 50) @ CANTON_VOTES > 11.5
    return dict(p_pass=passed.mean(), low=np.percentile(people, 10), high=np.percentile(people, 90))


def predict(model, votes):
    """Forecast `votes` with a fitted model. Uses polls and party positions where available."""
    noise = draw_noise()
    rows = []
    for i in votes.index:
        v = votes.loc[[i]].copy()
        early = '_early' if v.camp.isna().all() else ''  # parties have not decided yet

        # 1. National forecast
        v['national'] = apply(model['national' + early], v)
        yes = v.national[i]

        # 2. Polls: both pollsters if both have polled the vote, otherwise the one that has
        polled = [p for p in POLLSTERS if pd.notna(v[p][i])]
        polls = model['polls']['both' if len(polled) == 2 else polled[0]] if polled else None
        if polls:
            yes = apply(polls, v)[0]

        # 3. Cantons, shifted so that their weighted mean is `yes`
        weight = v[CANTON_WEIGHT].to_numpy(float)[0]
        gaps = canton_gaps(model['cantons' + early], v)[0]
        cantons = yes + gaps - gaps @ weight
        cov = model['covariance'] * (EARLY_INFLATION if early else 1)
        if polls:
            cov = with_national_sd(cov, weight, polls['sd'])
        rows.append(dict(anr=v.anr[i], date=v.date[i], title=v.title[i], national=v.national[i], yes=yes,
                         **simulate(cantons, cov, weight, v.double_majority[i], noise)))
    return pd.DataFrame(rows, index=votes.index)


def forecast(train, votes):
    """Fit the model on `train` and forecast `votes`."""
    return predict(fit(train), votes)
