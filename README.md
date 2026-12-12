# ETF predictor
[![Pipeline: 1. Update Seed](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/update_etf_seed.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/update_etf_seed.yml)
[![Pipeline: 2. Run Batch](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/manual_batch.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/manual_batch.yml)
[![Pipeline: 3. Quarterly Variable Review](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/variable_review.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/variable_review.yml)
[![CI: Pre-Merge Checks](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kleinnconrad/ml.prediction.etf/actions/workflows/ci.yml)

Every Saturday this project ranks about 170 ETFs listed on Xetra by how likely each one is to gain at least 10% over the next six months. The top 10% of that ranking are marked `Up`.

[Dashboard](https://kleinnconrad.github.io/ml.prediction.etf/) | [Full documentation](docs/DOCUMENTATION.md) | [Changelog](CHANGELOG.md)

## Table of contents
- [Current up ETFs](#current-up-etfs)
- [How it works](#how-it-works)
- [How good is the model?](#how-good-is-the-model)
- [Running it](#running-it)
- [Repository layout](#repository-layout)
- [Further reading](#further-reading)

## Current up ETFs

<!-- BEGIN GENERATED: up-etfs -->
18 ETFs are Up out of 177 ranked in the run of 2026-12-12 on the closing prices of 2026-12-11.

| Rank | ETF | Ticker | Close (EUR) |
|---:|---|---|---:|
| 1 | UBS(I)-S.G.P.G.M.U.E.DLD | UBUD.DE | 44.87 |
| 2 | L+G-L+G GOLD MIN.U.E. DLA | ETLX.DE | 94.28 |
| 3 | VANECK GOLD MINERS UC.ETF | G2X.DE | 83.74 |
| 4 | ISV-GOLD.PROD.U.ETF DLA | IS0E.DE | 34.67 |
| 5 | SSSPDR S+P US EN.SL.SC.UE | ZPDE.DE | 44.36 |
| 6 | ISHSV-S+P500ENER.SECT.DLA | QDVF.DE | 11.61 |
| 7 | XTR.MSCI KOREA 1C | DBX8.DE | 168.36 |
| 8 | ISHS-MSCI KOREA DL D | IQQK.DE | 94.89 |
| 9 | X(IE)-MSCI WO.ENERGY 1CDL | XDW0.DE | 66.43 |
| 10 | L+G-L+G CYB.SEC.U.E.DLA | USPY.DE | 51.09 |
| 11 | AMUNDI MSCI USA DLY2XLEV | 18MF.DE | 30.53 |
| 12 | VANECK J. GOLD MIN.UC.ETF | G2XJ.DE | 81.96 |
| 13 | XTR.MSCI TAIWAN 1C | DBX5.DE | 111.12 |
| 14 | XTR.MSCI BRAZIL 1C | XMBR.DE | 52.43 |
| 15 | ISHSV-MSCI POLAND DL ACC | IBCJ.DE | 34.73 |
| 16 | ISHS-MSCI TAIWAN DL D | IQQT.DE | 142.52 |
| 17 | INVESCOMI S+P 500 ACC A | P500.DE | 13.29 |
| 18 | IS MSCI AC FEXJ.U.ETF DLD | IQQF.DE | 72.29 |
<!-- END GENERATED: up-etfs -->

The weekly batch run rewrites this table. ETFs that track the same index get nearly the same rank, so one exposure can appear more than once. The list is the output of a statistical model and not investment advice.

## How it works

| Stage | What happens | Runs |
|---|---|---|
| Universe | ETFs and ETCs traded in euro on Xetra with at least 10 years of history and more than EUR 1 million of daily turnover. | Weekly (Sunday) |
| Ranking | One logistic regression for all ETFs, fed with 9 price features. Each feature enters as the ETF's rank among all ETFs of the same day, so the model compares ETFs with each other and does not forecast the market. The top 10% are `Up`. | Weekly (Saturday) |
| Model gate | The walk-forward validation is redone on every run. If it shows no ranking skill, no ETF is `Up`. | Weekly (Saturday) |
| Variable review | Tests whether another feature set would rank the ETFs better. It opens a pull request only if a fixed switch rule holds. | Quarterly |

An ETF counts as a gain if its close 126 trading days later is at least 10% above the close of the scoring day. All parameters are in `config/settings.yaml`.

## How good is the model?

<!-- BEGIN GENERATED: model-metrics -->
![Share of ETFs per score group that gained at least 10% within 126 trading days](docs/charts/lift_hit_rate.svg)

The ETFs of every test date are split into 10 groups of equal size by their model score. In the top group, 45.8% of the ETFs gained at least 10% within 126 trading days. In the bottom group it was 5.4%, and among all ranked ETFs 34.5% (the dashed line). The axis starts at 25%, not at zero, to make the differences between the groups visible. Group 10 lies below that start and is drawn as a short, pale bar with its value.

![Mean return per score group over the next 126 trading days](docs/charts/lift_mean_return.svg)

The mean return over those 126 trading days was 9.2% in the top group, 1.2% in the bottom group and 6.2% for all ranked ETFs. Without 2025, the best year of the top group, its mean return was 7.0%, against 5.5% for all ranked ETFs.

Measured out of sample on 89 month-ends from 2019 to 2026. AUC of the ranking: 0.669 (95% interval 0.641 to 0.714). Model gate: passed. Recomputed in the run of 2026-12-12.
<!-- END GENERATED: model-metrics -->

The weekly batch run redraws the charts and rewrites the numbers as well. If the model had no skill, all bars would end at the dashed line; an AUC of 0.5 says the same. Much of the ranking is a ranking by volatility: the universe mixes equity, bond and money-market ETFs, and volatile ETFs reach a 10% gain more often. The numbers were measured on past data, on ETFs that still exist today and without trading costs.

## Running it

```bash
uv sync
uv run python src/main.py --price-cache .price_cache    # rank all target ETFs and write the batch report
uv run python src/main.py --ticker SXR8.DE              # also log the rank and the feature contributions of one ETF
uv run streamlit run src/app.py                         # run the model on demand in a browser
uv run pytest                                           # offline unit tests
```

The scheduled runs happen in GitHub Actions and commit their results, including the two generated sections above.

## Repository layout

| Folder | Content |
|---|---|
| `.claude/` | Settings and tooling for Claude Code sessions. |
| `.github/` | GitHub Actions workflows and the Dependabot configuration. |
| `artifacts/` | The batch report read by the dashboard, its archive (`history/`), the uplift report and the reports of the variable reviews. |
| `config/` | Parameters (`settings.yaml`), the target list, the ETF seed list and the Xetra instrument dump. |
| `devcontainer/` | Devcontainer configuration. |
| `docs/` | The full documentation (`DOCUMENTATION.md`), the charts shown above (`charts/`), feature engineering details and the GLM checklist. |
| `scripts/` | Target list curation and the entry point of the quarterly variable review. |
| `src/` | Core logic: settings, prices, features, model, variable review, reports and the Streamlit app. See [src/readme.md](src/readme.md). |
| `tests/` | Offline unit tests (pytest) on synthetic price data. |
| `utilities/` | Auxiliary tools such as the return on investment calculator. |
| `index.html` | Dashboard of the latest batch report. |

## Further reading

The details are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md):

- [Motivation](docs/DOCUMENTATION.md#motivation-for-etf-ranking) and [why one pooled model](docs/DOCUMENTATION.md#from-per-etf-models-to-one-pooled-model-200)
- [Model architecture](docs/DOCUMENTATION.md#model-architecture): target, features, eligibility, validation and the model gate in full
- [Quarterly variable review](docs/DOCUMENTATION.md#quarterly-variable-review)
- [Expected performance and limitations](docs/DOCUMENTATION.md#expected-performance-and-limitations)
- [Configuration](docs/DOCUMENTATION.md#configuration-configsettingsyaml), [data source](docs/DOCUMENTATION.md#data-source), [target ETF list](docs/DOCUMENTATION.md#target-etf-list) and [outputs](docs/DOCUMENTATION.md#outputs)
- [Workflows](docs/DOCUMENTATION.md#automated-workflows), [local execution](docs/DOCUMENTATION.md#execution-local--development), [dependencies](docs/DOCUMENTATION.md#dependency-management), [CI](docs/DOCUMENTATION.md#continuous-integration), [releases](docs/DOCUMENTATION.md#release-process) and [Docker deployment](docs/DOCUMENTATION.md#cloud-deployment-docker)

To hedge a portfolio built from the Up ETFs, see the companion repository [ml.prediction.depothedging](https://github.com/kleinnconrad/ml.prediction.depothedging).

Copyright (c) 2026 Conrad Kleinn. All rights reserved.
