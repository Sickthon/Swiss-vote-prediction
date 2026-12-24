# Swiss vote model

This model forecasts Swiss federal votes: the national yes share, a range around it, and the chance of passing. It uses only what is known before voting day, namely the type of vote, the recommendations of parties and authorities, and the polls by gfs.bern (for SRG) and LeeWas (for 20 Minuten and Tamedia).

**[Try it in the browser](https://sickthon.github.io/Swiss-vote-prediction/)**: pick a vote or enter your own numbers.

## How well it works

We forecast each ballot day from 2020 to 2026 using only earlier votes. For the 66 votes that had polls, the results are:

| | Average error (points) | Right side of 50% |
|---|---|---|
| Without polls | 7.6 | 48 of 66 |
| Plain average of the latest SRG and LeeWas polls | 4.8 | 62 of 66 |
| **Model with SRG polls only** | **4.1** | **59 of 66** |

**The forecasts come from a different model than the one in this table.** `predict.py` uses the LeeWas polls as well, when both pollsters have polled a vote. That model also has an average error of 4.1 points, but gets 57 of 66 on the right side.

Both versions come closer to the final yes share than the plain poll average, which in turn picks the winner more often. The largest misses are votes where the public goes against the parties: for the 13th pension payment (2024), the SRG-only version said 46%, and 58% voted yes. Expect somewhat larger errors on new votes, because the model was designed with these 66 already known.

## Run it

You need Python 3.11 or newer.

```
pip install -r requirements.txt
python predict.py     # forecasts the scheduled votes, takes a few seconds
python evaluate.py    # tests both versions, takes one to two minutes
```

To forecast a new vote, first run `python data/update.py` to download the current data. Then add the polls to `data/polls.csv` under the vote's Swissvotes number (`anr`).

## How the model works

The model first forecasts the national result from politics alone, then corrects it with polls, and finally spreads it over the cantons. All shares are in percent.

**1. National forecast.** A ridge regression predicts the yes share in the whole country, before any polls. Fitted on the 486 votes since 1971, it is:

```math
\hat y_{\text{nat}} = \beta_{0,t} + \beta_{1,t} \cdot \text{yes camp} + 3.6 \cdot \text{council} + 0.034 \cdot \text{parliament}
```

The party recommendations (*Parolen*) enter through the *yes camp*: of all parties recommending yes or no, weighted by voter share, the part recommending yes. The constant $\beta_{0,t}$ and the weight $\beta_{1,t}$ depend on the type of vote $t$:

| Type of vote $t$ | $\beta_{0,t}$ | $\beta_{1,t}$ |
|---|---|---|
| Mandatory referendum | 18.0 | 0.486 |
| Optional referendum | 30.8 | 0.253 |
| Popular initiative | 27.6 | 0.367 |
| Counter-proposal or tie-break question | 20.9 | 0.455 |

*Council* is the Federal Council's recommendation (+1 for yes, −1 for no, 0 for none), and *parliament* is the yes share in the National Council. Until the parties have decided, a simpler version replaces the yes camp with the yes share in the Council of States.

*Why do party recommendations matter?* Many voters follow their party, and the recommendations also show how broad the support for a proposal is. Voters follow only partly, though, so the weights are well below 1. Take an initiative backed only by the SP and the Greens, which gives a yes camp of 29.5%. If the GLP joins them, the yes camp grows by 7.9 points to 37.5%, and the forecast rises by $0.367 \cdot 7.9 = 2.9$ points before polls. Once both polls are in, only $0.26 \cdot 2.9 = 0.8$ points of that remain, because the polls already reflect most of it.

The formula describes a pattern in past votes, not proof that a recommendation changes votes. Parliament also carries much of the same information: from 2010 to 2026, the version without party recommendations was just as accurate (average error 8.5 points, against 8.6 with them).

**2. Polls.** A linear regression combines $\hat y_{\text{nat}}$ with the latest poll of each pollster into the final forecast $\hat y$. Fitted on the 82 votes since 2017 that both have polled, it is:

```math
\hat y = -11.8 + 0.26 \cdot \hat y_{\text{nat}} + 0.54 \cdot \text{SRG} + 0.39 \cdot \text{LeeWas} - 0.2 \cdot \text{initiative}
```

*SRG* and *LeeWas* are yes shares among decided voters, and *initiative* is 1 for a popular initiative and 0 otherwise. The main effect is to correct the polls downwards, because results usually come in below the last poll. With only one pollster, a separate regression uses its latest poll and the change since its first one. Without polls, $\hat y = \hat y_{\text{nat}}$.

**3. Cantons.** Many votes need a majority of both the people and the cantons. One ridge regression per canton therefore predicts how far the canton lies from the national result. Here the recommendation of each larger party and of four associations counts separately, because the same party can carry different weight in different cantons. Around these cantonal forecasts, the model draws 10,000 random outcomes. Their errors are correlated between cantons as in the past 25 years, and polls reduce the national part of the error. The chance of passing is the share of outcomes in which the vote passes.

## Files

| File | Content |
|---|---|
| `model.py` | The model. Start with `forecast()` at the bottom, which runs the three steps in order. |
| `predict.py` | Forecasts for the scheduled votes |
| `evaluate.py` | The test on 2020 to 2026. Writes every forecast to `evaluation.csv`. |
| `docs/index.html` | The [web page](https://sickthon.github.io/Swiss-vote-prediction/), with the fitted model built in |
| `export.py` | Writes the fitted model into the web page. Run it after changing the data or the model. |
| `test_website.py` | Checks that the web page and `model.py` give the same forecasts. Needs Node.js. |
| `data/votes.csv` | All votes since 1970, with the column names of the [Swissvotes codebook](https://swissvotes.ch/page/dataset) |
| `data/polls.csv` | SRG polls since 2008 and LeeWas polls since 2017, each with its source |
| `data/update.py` | Rebuilds `votes.csv` from the official sources |

## Data and license

- **Votes:** Swissvotes, the database of Swiss federal votes, Année Politique Suisse, University of Bern, [swissvotes.ch](https://swissvotes.ch), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reduced to votes since 1970 and the columns used here.
- **Cantonal results missing there (2024 to 2026):** Federal Statistical Office, via [opendata.swiss](https://ckan.opendata.swiss/dataset/echtzeitdaten-am-abstimmungstag-zu-eidgenoessischen-abstimmungsvorlagen), under its [terms of use](https://opendata.swiss/terms-of-use#terms_by_ask).
- **SRG polls:** SRG trend surveys, conducted by [gfs.bern](https://cockpit.gfsbern.ch) for SRG SSR. The second-wave yes shares of votes 648 and 651 are approximate, because the report gives them only in words.
- **LeeWas polls:** pre-vote surveys, conducted by [LeeWas](https://leewas.ch) for 20 Minuten and Tamedia.

The code is under the [MIT license](LICENSE). The data keeps the terms of its sources.
