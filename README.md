# Swiss vote model

Predicts the result of Swiss federal votes: the national yes share, a range around it, and the chance of passing. It uses only what is known before voting day: the type of vote, the recommendations of parties and authorities, and the opinion polls by gfs.bern (for SRG) and LeeWas (for 20 Minuten and Tamedia).

## How well it works

Tested on the 66 votes from 2020 to 2026 that had polls. Each ballot day is forecast using only earlier votes.

| | Average error (points) | Right side of 50% |
|---|---|---|
| Without polls | 7.6 | 48 of 66 |
| Plain average of the latest SRG and LeeWas polls | 4.8 | 62 of 66 |
| **Model with SRG polls only** | **4.1** | **59 of 66** |

**These are not the results of the model used for forecasts.** The table evaluates a version that uses only the SRG polls by gfs.bern. `predict.py` uses the SRG and LeeWas polls together when both exist. On the same votes, that model has an average error of 4.1 points and is on the right side of 50% in 57 of 66.

Both versions are closer to the final yes share than the plain poll average, but the average picked the winner more often.

The model misses most when voters go against the parties: before the 13th pension payment (2024), the SRG-only version said 46%, and 58% voted yes. The model was also designed with these votes already known, so expect somewhat larger errors on new ones.

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python evaluate.py    # tests both versions, writes evaluation.csv
python predict.py     # forecasts the scheduled votes
```

The test takes one to two minutes, the forecasts a few seconds.

## How the model works

It has three steps, all in `model.py`. All shares are in percent.

**1. National model.** A ridge regression on votes since 1971. Its main input is the *yes camp* $c$: the voter share of the parties recommending yes, out of all parties recommending yes or no.

```math
\hat y_{\text{nat}} = \beta_0 + \beta_{\text{type}} + (\beta_c + \gamma_{\text{type}}) \cdot c + \beta_1 \cdot \text{council} + \beta_2 \cdot \text{parliament}
```

Here $\hat y_{\text{nat}}$ is the predicted yes share in the whole country, before any polls are used. The hat means "predicted", and "nat" stands for national, as opposed to the forecasts for single cantons in step 3.

*Type* is mandatory referendum, optional referendum, popular initiative or counter-proposal. *Council* is the Federal Council's recommendation (+1 or −1), and *parliament* is the yes share in the National Council. In the code, $c$ is centred at 50 in the $\gamma$ terms. Before the parties have decided, an early version without $c$ is used, with the Council of States' yes share added.

**2. Polls.** A linear regression combines step 1 with the latest poll of each pollster. Fitted on the 82 votes since 2017 that both have polled, it is:

```math
\hat y = -11.8 + 0.26 \cdot \hat y_{\text{nat}} + 0.54 \cdot \text{SRG} + 0.39 \cdot \text{LeeWas} - 0.2 \cdot \text{initiative}
```

The result $\hat y$ is the final forecast of the national yes share. It uses $\hat y_{\text{nat}}$ from step 1 as one input next to the polls. Without polls, $\hat y = \hat y_{\text{nat}}$. *SRG* and *LeeWas* are the yes shares among decided voters, and *initiative* is 1 for a popular initiative and 0 otherwise. The regression mostly corrects one pattern: results usually come in below the last poll. If only one pollster has polled a vote, a regression for that pollster is used, which also looks at the change since its first poll. The typical error $\sigma$ of each regression is measured by leaving out one ballot day at a time.

**3. Cantons.** Many votes need a majority of the people and of the cantons. For each canton, a ridge regression predicts its gap to the national result. These gaps are added to the forecast $\hat y$. The model then draws 10,000 results with random errors that are correlated between cantons, as they were in the past 25 years. If there is a poll, the national part of the error has standard deviation $\sigma$. The chance of passing is the share of draws in which the vote passes.

Wherever the model learns from its own past errors, each past year is predicted from earlier years only.

## Files

| File | Content |
|---|---|
| `model.py` | The model. Start with `forecast()` at the bottom, which runs the three steps in order. |
| `evaluate.py` | The test on 2020 to 2026, with SRG polls only and with both pollsters |
| `predict.py` | Forecasts for votes without a result yet |
| `data/votes.csv` | All votes since 1970, with recommendations and results. Column names are those of the [Swissvotes codebook](https://swissvotes.ch/page/dataset). |
| `data/polls.csv` | One row per vote, pollster and wave: percent yes and no, and the source. SRG since 2008, LeeWas since 2017. |
| `data/update.py` | Downloads the current data and rebuilds `votes.csv` |

To forecast a new vote, run `python data/update.py`, add its polls to `data/polls.csv` under its Swissvotes number (`anr`), and run `python predict.py`.

## Data sources

- **Votes:** Swissvotes, the database of Swiss federal votes, Année Politique Suisse, University of Bern, [swissvotes.ch](https://swissvotes.ch), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reduced here to the columns the model uses and to votes since 1970.
- **Cantonal results missing in Swissvotes (2024 to 2026):** Federal Statistical Office, via [opendata.swiss](https://ckan.opendata.swiss/dataset/echtzeitdaten-am-abstimmungstag-zu-eidgenoessischen-abstimmungsvorlagen), under its [terms of use](https://opendata.swiss/terms-of-use#terms_by_ask).
- **SRG polls:** SRG trend surveys, conducted by [gfs.bern](https://cockpit.gfsbern.ch) for SRG SSR.
- **LeeWas polls:** pre-vote surveys, conducted by [LeeWas](https://leewas.ch) for 20 Minuten and Tamedia.

The poll figures were taken from the pollsters' published reports, and `data/polls.csv` links the report for each one. The second-wave SRG yes shares of votes 648 and 651 are approximate, because the report gives them only in words.

## License

The code is under the [MIT license](LICENSE). The data belongs to the sources above and keeps their terms.
