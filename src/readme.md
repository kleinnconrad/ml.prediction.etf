# Source Code

## Table of Contents
- [Modules](#modules)
- [Runtime View](#runtime-view)

## Modules

This directory contains the core logic of the pooled ETF ranking model. The modules import each other as top-level modules (`from config import ...`); the entry points add this directory to the Python path.

* `config.py`: Repository paths, `load_settings()` for `config/settings.yaml` and `load_universe()` for the target list `config/batch_targets.json` and `load_instrument_names()` for the ETF names of the Xetra T7 dump.
* `prices.py`: Batch download of the adjusted daily prices of the target ETFs, the market index and the macro factor tickers from Yahoo Finance with retries, and the CSV price cache.
* `features.py`: The feature registry (277 named features in 16 families, among them the macro exposure family), the eligibility rule, the within-date percentile ranks, the month-end long panel and the label.
* `modeling.py`: The pooled L2 logistic regression, the yearly walk-forward validation with the per-date AUC and its block-bootstrap interval, the lift table per score group (`score_group_table()`) and the top group's mean return without its best test year (`top_group_without_best_year()`), the model gate, the ranking with the Up decision (top `up_share`) and the per-ETF entries of the batch report.
* `variable_review.py`: The quarterly champion-challenger review of the feature set: candidate pool, selection procedures (stepwise with ANOVA prefilter, lasso, Fama-MacBeth screen, all candidates), walk-forward comparison, multiple-testing correction, switch rule, reports and the settings update.
* `reporting.py`: Logging setup, the atomic JSON and text writers and the batch report `artifacts/latest_batch_results.json`.
* `readme_summary.py`: Renders the ETFs that are Up and the walk-forward validation of a batch report (the hit rate and the mean forward return per score group as two SVG bar charts in `docs/charts/`, the AUC and the model gate) as markdown and writes them between the `BEGIN GENERATED` and `END GENERATED` comments of the root `README.md` (`update_readme()`). `main.py` calls it with `--readme`.
* `lift_chart.py`: Draws one bar per score group and a dashed reference line as an SVG document (`render_bar_chart()`), without a plotting library.
* `uplift.py`: The archive of the batch reports (`artifacts/history/`) and the uplift report `artifacts/uplift_report.json`: the realized returns of the Up and Not Up cohorts of the archived reports of 1, 3 and 6 months ago against all ranked ETFs.
* `main.py`: Command line entry point of the batch run.
* `app.py`: Streamlit app that runs the pooled model on demand and shows the gate, the validation, the ranking and the details of one ETF.

## Runtime View

```mermaid
sequenceDiagram
    participant User as CLI / Workflow / Web App
    participant Main as main.py / app.py
    participant Prices as prices.py
    participant Model as modeling.py
    participant Features as features.py
    participant Ext as Yahoo Finance
    participant FS as artifacts/

    User->>Main: Run the batch or start an analysis
    Main->>Prices: fetch_price_panel(target ETFs)
    Prices->>Ext: Batched downloads with retries
    Ext-->>Prices: Prices of ETFs, market index, macro factors
    Prices-->>Main: PricePanel
    Main->>Model: run_pooled_model(prices, settings)
    Model->>Features: Feature panel, eligibility, month-end ranks, labels
    Features-->>Model: Long panel
    Model->>Model: Walk-forward validation, gate, final fit, ranking
    Model-->>Main: ModelResult
    Main->>FS: latest_batch_results.json, history archive, uplift_report.json (batch run)
    Main-->>User: Ranking, gate and validation
```
