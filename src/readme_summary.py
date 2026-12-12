"""
Generated sections of the root README.md: the table of the ETFs that are currently Up and
the validation of the pooled model (hit rate and mean forward return per score group as
SVG charts under docs/charts, AUC and model gate). Both are rendered from the batch
report and written between marker comments, so the weekly batch run keeps them current
(src/main.py --readme).
"""
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lift_chart import bar_axis_ticks, render_bar_chart
from reporting import write_text_atomic

logger = logging.getLogger(__name__)

UP_ETFS_BLOCK = 'up-etfs'
MODEL_METRICS_BLOCK = 'model-metrics'
NOT_AVAILABLE = 'n/a'
# Lift charts: folder relative to the README and the file names
CHART_DIR = 'docs/charts'
HIT_RATE_CHART = 'lift_hit_rate.svg'
RETURN_CHART = 'lift_mean_return.svg'


def block_markers(name: str) -> Tuple[str, str]:
    """Returns the begin and end marker comments of a generated README block."""
    return f"<!-- BEGIN GENERATED: {name} -->", f"<!-- END GENERATED: {name} -->"


def replace_block(text: str, name: str, body: str) -> str:
    """
    Replaces the content between the markers of a generated block.

    Args:
        text (str): The README text.
        name (str): Block name used in the marker comments.
        body (str): New content of the block (without the markers).

    Returns:
        str: The text with the block replaced.

    Raises:
        ValueError: If the text does not contain exactly one begin and one end marker
            of the block, in this order.
    """
    begin, end = block_markers(name)
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
        raise ValueError(f"README block '{name}' needs exactly one begin and one end marker")
    head = text[:text.index(begin) + len(begin)]
    tail = text[text.index(end):]
    return f"{head}\n{body.strip()}\n{tail}"


def _percent(value: Optional[float], digits: int = 1) -> str:
    """Formats a share (0.401) as a percentage (40.1%), or 'n/a' if it is missing."""
    return NOT_AVAILABLE if value is None else f"{100 * value:.{digits}f}%"


def _cell(value: Any) -> str:
    """Makes a value safe for a markdown table cell (single spaces, escaped pipes)."""
    return re.sub(r'\s+', ' ', str(value)).strip().replace('|', '\\|')


def _run_date(report: Dict[str, Any]) -> str:
    """Returns the date part of the report's execution time."""
    return str(report.get('execution_time', ''))[:10] or NOT_AVAILABLE


def _target(report: Dict[str, Any]) -> Tuple[str, Any]:
    """Returns the target of a report as text: the threshold ('10%') and the horizon in trading days."""
    target = report.get('target') or {}
    return _percent(target.get('threshold'), 0), target.get('horizon_days', NOT_AVAILABLE)


def render_up_etfs(report: Dict[str, Any], names: Optional[Dict[str, str]] = None) -> str:
    """
    Renders the ETFs that are Up in a batch report as a markdown table, ordered by rank.

    Args:
        report (Dict[str, Any]): The batch report.
        names (Optional[Dict[str, str]]): Instrument names by ticker; an ETF without a
            name is shown with its ticker only.

    Returns:
        str: Markdown of the block.
    """
    names = names or {}
    model = report.get('model') or {}
    up = [entry for entry in report.get('results', []) if entry.get('prediction_class') == 1]
    up.sort(key=lambda entry: (entry.get('rank') or float('inf'), entry.get('ticker', '')))

    scoring_date = report.get('scoring_date')
    run = f"the run of {_run_date(report)}" + (f" on the closing prices of {scoring_date}" if scoring_date else "")
    n_ranked = (model.get('cross_section') or {}).get('n_ranked')
    if (model.get('gate') or {}).get('passed') is False:
        return f"No ETF is Up in {run}: the model gate failed."
    if not up:
        return f"No ETF is Up in {run}."

    of_ranked = f" out of {n_ranked} ranked" if n_ranked else ""
    noun = "ETF is" if len(up) == 1 else "ETFs are"
    lines: List[str] = [f"{len(up)} {noun} Up{of_ranked} in {run}.", "",
                        "| Rank | ETF | Ticker | Close (EUR) |", "|---:|---|---|---:|"]
    for entry in up:
        ticker = entry.get('ticker', '')
        price = entry.get('latest_price')
        lines.append(f"| {entry.get('rank', NOT_AVAILABLE)} | {_cell(names.get(ticker, ''))} | {_cell(ticker)} "
                     f"| {NOT_AVAILABLE if price is None else f'{price:.2f}'} |")
    return "\n".join(lines)


def _auc_text(validation: Dict[str, Any]) -> str:
    """Formats the validation AUC with its 95% interval."""
    auc, interval = validation.get('auc_mean'), validation.get('auc_ci') or [None, None]
    text = NOT_AVAILABLE if auc is None else f"{auc:.3f}"
    if interval[0] is not None and interval[1] is not None:
        text += f" (95% interval {interval[0]:.3f} to {interval[1]:.3f})"
    return text


def _test_period(validation: Dict[str, Any]) -> str:
    """Formats the number of test dates and the test years."""
    years = [y['year'] for y in validation.get('years') or [] if y.get('year') is not None]
    period = f" from {min(years)} to {max(years)}" if years else ""
    return f"{validation.get('n_dates', NOT_AVAILABLE)} month-ends{period}"


def _gate_text(gate: Dict[str, Any]) -> str:
    """Formats the result of the model gate."""
    return {True: "passed", False: f"failed ({gate.get('reason')})"}.get(gate.get('passed'), NOT_AVAILABLE)


def _lift_groups(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns the score groups of a report's validation that can be charted."""
    validation = (report.get('model') or {}).get('validation') or {}
    candidates = [g for g in validation.get('score_groups') or []
                  if g.get('hit_rate') is not None and g.get('mean_fwd') is not None and g.get('n')]
    return candidates if len(candidates) >= 2 and validation.get('base_rate') is not None else []


def _mean_return(groups: List[Dict[str, Any]]) -> float:
    """Returns the mean forward return of all rows of the score groups, in percent."""
    return 100 * sum(g['n'] * g['mean_fwd'] for g in groups) / sum(g['n'] for g in groups)


def _without_best_year(validation: Dict[str, Any]) -> str:
    """
    Returns the sentence on the top group's mean return without its best test year, or
    an empty text if the validation does not report it.
    """
    without = validation.get('top_group_without_best_year') or {}
    if any(without.get(key) is None for key in ('year', 'mean_fwd', 'all_mean_fwd')):
        return ""
    return (f" Without {without['year']}, the best year of the top group, its mean return was "
            f"{100 * without['mean_fwd']:.1f}%, against {100 * without['all_mean_fwd']:.1f}% for all ranked ETFs.")


def render_lift_charts(report: Dict[str, Any]) -> Dict[str, str]:
    """
    Renders the two lift charts of a batch report as SVG documents.

    Args:
        report (Dict[str, Any]): The batch report.

    Returns:
        Dict[str, str]: SVG text by file name (HIT_RATE_CHART, RETURN_CHART); empty if
        the report has no lift table.
    """
    groups = _lift_groups(report)
    if not groups:
        return {}
    threshold, horizon = _target(report)
    base_rate = report['model']['validation']['base_rate']
    share = 100 / len(groups)
    labels = [str(g['group']) for g in groups]
    x_label = f"Score group (1 = top {share:.0f}% of the daily ranking, {len(groups)} = bottom {share:.0f}%)"
    return {
        HIT_RATE_CHART: render_bar_chart(
            f"Share of ETFs that gained at least {threshold} within {horizon} trading days",
            "Share of the group", x_label, labels, [100 * g['hit_rate'] for g in groups],
            100 * base_rate, "All ranked ETFs", include_zero=False),
        RETURN_CHART: render_bar_chart(
            f"Mean return over the next {horizon} trading days",
            "Mean return", x_label, labels, [100 * g['mean_fwd'] for g in groups],
            _mean_return(groups), "All ranked ETFs", include_zero=True),
    }


def render_model_metrics(report: Dict[str, Any]) -> str:
    """
    Renders the walk-forward validation of the pooled model: the two lift charts (as
    images, see `render_lift_charts()`), the AUC and the gate.
    A report without the lift table (written before `score_groups` existed) is rendered
    as a table of the overall metrics.

    Args:
        report (Dict[str, Any]): The batch report.

    Returns:
        str: Markdown of the block.
    """
    model = report.get('model') or {}
    validation = model.get('validation') or {}
    run_date = _run_date(report)
    if not validation:
        return f"The run of {run_date} published no validation of the model."

    top = _percent((model.get('cross_section') or {}).get('up_share'), 0)
    threshold, horizon = _target(report)
    gate_text = _gate_text(model.get('gate') or {})
    base_rate = validation.get('base_rate')

    groups = _lift_groups(report)
    if groups:
        hit_rates = [100 * g['hit_rate'] for g in groups]
        returns = [100 * g['mean_fwd'] for g in groups]
        axis_start = bar_axis_ticks(hit_rates, 100 * base_rate, include_zero=False)[0]
        axis_note = (f" The axis starts at {axis_start:g}%, not at zero, to make the differences between the "
                     f"groups visible." if axis_start > 0 else "")
        below = [str(g['group']) for g, rate in zip(groups, hit_rates) if rate < axis_start]
        if below:
            if len(below) == 1:
                axis_note += (f" Group {below[0]} lies below that start and is drawn as a short, pale bar "
                              f"with its value.")
            else:
                axis_note += (f" Groups {', '.join(below)} lie below that start and are drawn as short, pale "
                              f"bars with their values.")
        return "\n".join([
            f"![Share of ETFs per score group that gained at least {threshold} within {horizon} trading days]"
            f"({CHART_DIR}/{HIT_RATE_CHART})",
            "",
            f"The ETFs of every test date are split into {len(groups)} groups of equal size by their model "
            f"score. In the top group, {hit_rates[0]:.1f}% of the ETFs gained at least {threshold} within "
            f"{horizon} trading days. In the bottom group it was {hit_rates[-1]:.1f}%, and among all ranked "
            f"ETFs {100 * base_rate:.1f}% (the dashed line).{axis_note}",
            "",
            f"![Mean return per score group over the next {horizon} trading days]({CHART_DIR}/{RETURN_CHART})",
            "",
            f"The mean return over those {horizon} trading days was {returns[0]:.1f}% in the top group, "
            f"{returns[-1]:.1f}% in the bottom group and {_mean_return(groups):.1f}% for all ranked ETFs."
            f"{_without_best_year(validation)}",
            "",
            f"Measured out of sample on {_test_period(validation)}. AUC of the ranking: {_auc_text(validation)}. "
            f"Model gate: {gate_text}. Recomputed in the run of {run_date}.",
        ])

    excess = validation.get('top_minus_universe_fwd')
    excess_text = NOT_AVAILABLE if excess is None else f"{100 * excess:+.1f} percentage points"
    rows = [
        ("Out-of-sample AUC of the ranking (0.5 is chance)", _auc_text(validation)),
        ("Test dates", _test_period(validation)),
        ("Test dates with an AUC above 0.5", _percent(validation.get('share_dates_above_half'), 0)),
        (f"ETFs in the top {top} that gained at least {threshold}",
         f"{_percent(validation.get('top_hit_rate'))}, against {_percent(base_rate)} of all ranked ETFs"),
        (f"{horizon}-day return of the top {top} minus all ranked ETFs", excess_text),
        ("Model gate", gate_text),
    ]
    lines = ["| Metric | Value |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    lines.extend(["", f"Walk-forward validation, recomputed in the run of {run_date}."])
    return "\n".join(lines)


def update_readme(readme_path: Path, report: Dict[str, Any], names: Optional[Dict[str, str]] = None) -> bool:
    """
    Rewrites the generated blocks of the README from a batch report and writes the lift
    charts they show to CHART_DIR next to the README.

    A missing file, missing markers or a report with an unexpected structure do not stop
    the run: the README is a view of the report, and the report itself is already
    written at this point.

    Args:
        readme_path (Path): The README.md to update.
        report (Dict[str, Any]): The batch report.
        names (Optional[Dict[str, str]]): Instrument names by ticker.

    Returns:
        bool: True if the file was read and both blocks were rendered into it.
    """
    readme_path = Path(readme_path)
    try:
        text = readme_path.read_text(encoding='utf-8')
        updated = replace_block(text, UP_ETFS_BLOCK, render_up_etfs(report, names))
        updated = replace_block(updated, MODEL_METRICS_BLOCK, render_model_metrics(report))
        charts = render_lift_charts(report)
        # Everything is rendered before the first write, so a failure leaves all files as they were
        for name, svg in charts.items():
            write_text_atomic(readme_path.parent.joinpath(*CHART_DIR.split('/'), name), svg)
        if updated != text:
            write_text_atomic(readme_path, updated)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        logger.warning(f"The generated sections of {readme_path} were not updated: {e}")
        return False
    logger.info(f"Updated the Up ETFs and the model validation in {readme_path}.")
    return True
