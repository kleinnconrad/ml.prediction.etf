"""
Entry point of the ETF predictor: one pooled cross-sectional model for all target ETFs.

Downloads the prices of the target ETFs (config/batch_targets.json), the market index and
the macro factors, runs the pooled model (src/modeling.py) and writes the batch report
artifacts/latest_batch_results.json. Next to the batch report, it archives a compact copy as
history/YYYY-MM/report_YYYY-MM-DD.json and writes uplift_report.json, the realized returns of
the archived reports of 1, 3 and 6 months ago (src/uplift.py). The workflow
`Pipeline: 2. Run Batch` runs this module and commits the three outputs.

Usage (from the repository root):
    uv run python src/main.py [--ticker TICKER ...] [--price-cache DIR] [--output FILE]
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from config import BATCH_RESULTS_PATH, load_instrument_names, load_settings, load_universe
from modeling import ModelResult, etf_prediction, run_pooled_model
from prices import PricePanel, fetch_price_panel, load_price_panel, save_price_panel
from readme_summary import update_readme
from reporting import build_batch_report, configure_logging, write_json_atomic
from uplift import archive_path, compact_report, evaluate_uplift, prune_history

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """
    Parses the command line.

    Args:
        argv (Optional[Sequence[str]]): Arguments (default: sys.argv[1:]).

    Returns:
        argparse.Namespace: ticker, price_cache, output and readme.
    """
    parser = argparse.ArgumentParser(description="Pooled cross-sectional ranking of the target ETFs.")
    parser.add_argument('--ticker', nargs='+', default=[],
                        help="tickers to log in detail; tickers outside the target list are added to the ranking")
    parser.add_argument('--price-cache', type=Path, default=None,
                        help="directory of a CSV price cache: read if it exists, otherwise downloaded and written")
    parser.add_argument('--output', type=Path, default=BATCH_RESULTS_PATH,
                        help=f"batch report file (default: {BATCH_RESULTS_PATH.relative_to(BATCH_RESULTS_PATH.parents[1])}); "
                             "the archive history/ and uplift_report.json are written next to it")
    parser.add_argument('--readme', type=Path, default=None,
                        help="README.md whose generated sections (Up ETFs, model validation) and lift charts "
                             "are rewritten from the batch report; not updated without this option")
    return parser.parse_args(argv)


def load_prices(tickers: Sequence[str], history_years: int, settings: dict,
                cache: Optional[Path] = None) -> PricePanel:
    """
    Reads the prices from a cache, or downloads them (and fills the cache if one is given).

    Args:
        tickers (Sequence[str]): ETF tickers to rank.
        history_years (int): Years of history to download.
        settings (dict): Loaded settings.
        cache (Optional[Path]): Price cache directory.

    Returns:
        PricePanel: Prices of the ETFs, the market index and the macro factors.
    """
    if cache is not None and (cache / 'close.csv').exists():
        panel = load_price_panel(cache)
        unknown = sorted(set(tickers) - set(panel.close.columns) - set(panel.missing))
        if unknown:
            logger.warning(f"The price cache {cache} has no entry for {len(unknown)} tickers "
                           f"(delete it to download again): {unknown}")
        return panel
    panel = fetch_price_panel(tickers, history_years, settings)
    if cache is not None:
        save_price_panel(panel, cache)
    return panel


def log_ticker_details(result: ModelResult, tickers: Sequence[str]) -> None:
    """
    Logs the rank, probability and feature contributions of selected ETFs.

    Args:
        result (ModelResult): The pooled model result.
        tickers (Sequence[str]): Tickers to describe.
    """
    for ticker in tickers:
        if ticker not in result.results.index:
            logger.warning(f"{ticker}: no price data; not ranked.")
            continue
        entry = etf_prediction(result, ticker)
        logger.info(f"{ticker}: {entry['prediction_label']} (status {entry['status']}), rank {entry['rank']} of "
                    f"{entry['n_ranked']}, probability {entry['probability']}, top {entry['top_percent']}%")
        for name, contribution in (entry['logit_contributions'] or {}).items():
            logger.info(f"  {name}: percentile {entry['feature_percentiles'][name]}, "
                        f"log-odds contribution {contribution}")


def write_history_and_uplift(report: dict, prices: PricePanel, directory: Path, settings: dict) -> None:
    """
    Archives the batch report and writes the uplift report of the archived predictions.

    Args:
        report (dict): The batch report of this run.
        prices (PricePanel): The prices of this run (their closes measure the realized returns).
        directory (Path): Directory of the batch report; history/ and uplift_report.json go here.
        settings (dict): Loaded settings.
    """
    run_date = pd.Timestamp(report['execution_time']).date()
    history_dir = directory / 'history'
    archived = archive_path(history_dir, run_date)
    write_json_atomic(archived, compact_report(report))
    prune_history(history_dir, run_date, int(settings['history_retention_days']))
    uplift = evaluate_uplift(history_dir, prices.close, run_date, settings)
    write_json_atomic(directory / 'uplift_report.json', uplift)
    available = [label for label, horizon in uplift['horizons'].items() if horizon]
    logger.info(f"Archived {archived}; uplift report with {len(available)} of {len(uplift['horizons'])} "
                f"lookbacks: {available or 'none yet'}.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Runs the pooled model on the target ETFs and writes the batch report; with --readme,
    it also rewrites the generated sections of the README.

    Args:
        argv (Optional[Sequence[str]]): Command line arguments.

    Returns:
        int: Exit code 0.
    """
    configure_logging()
    args = parse_args(argv)
    settings = load_settings()
    universe: List[str] = list(dict.fromkeys(load_universe() + list(args.ticker)))
    history_years = int(settings['model_history_years']) + int(settings['feature_warmup_years'])
    logger.info(f"Pooled model run: {len(universe)} ETFs, {history_years} years of prices.")
    prices = load_prices(universe, history_years, settings, args.price_cache)
    result = run_pooled_model(prices, settings)
    report = build_batch_report(result, settings)
    write_json_atomic(args.output, report)
    logger.info(f"Wrote {args.output}: {len(report['results'])} ETFs, {len(result.up_tickers)} Up "
                f"(gate {'passed' if result.summary['gate']['passed'] else 'failed'}).")
    write_history_and_uplift(report, prices, args.output.parent, settings)
    if args.readme is not None:
        update_readme(args.readme, report, load_instrument_names())
    log_ticker_details(result, args.ticker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
