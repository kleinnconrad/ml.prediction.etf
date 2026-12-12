"""
Offline tests of the generated README sections (src/readme_summary.py): the table of the
Up ETFs with their instrument names, the lift charts and the text of the validation, the
replacement between the marker comments, the behavior without markers or file, the
instrument names of the Xetra T7 dump and the --readme option of the batch run.
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional
from xml.etree import ElementTree

import pytest

import main
from config import load_instrument_names
from conftest import ohlc_panel
from lift_chart import axis_ticks, bar_axis_ticks, lowest_regular_value
from prices import save_price_panel
from readme_summary import (CHART_DIR, HIT_RATE_CHART, MODEL_METRICS_BLOCK, RETURN_CHART, UP_ETFS_BLOCK,
                            block_markers, render_lift_charts, render_model_metrics, render_up_etfs,
                            replace_block, update_readme)

NAMES = {'AAA.DE': 'Alpha  World | UCITS ETF', 'BBB.DE': 'Beta Bonds UCITS ETF'}


def _entry(ticker: str, prediction_class: int, price: float, rank: Optional[int]) -> Dict[str, Any]:
    """Builds a result entry with the fields the README table reads."""
    return {'ticker': ticker, 'prediction_class': prediction_class, 'latest_price': price, 'rank': rank}


def _report(gate_passed: bool = True, groups: bool = False) -> Dict[str, Any]:
    """Builds a batch report with three Up ETFs, optionally with a lift table of three score groups."""
    validation: Dict[str, Any] = {
        'auc_mean': 0.6639, 'auc_ci': [0.6364, 0.7104], 'n_dates': 89, 'share_dates_above_half': 0.9101,
        'top_hit_rate': 0.4494, 'base_rate': 0.3461, 'top_minus_universe_fwd': 0.0274,
        'years': [{'year': 2019}, {'year': 2026}],
    }
    if groups:
        validation['score_groups'] = [
            {'group': 1, 'n': 300, 'hit_rate': 0.45, 'lift': 1.3, 'mean_fwd': 0.0999},
            {'group': 2, 'n': 300, 'hit_rate': 0.3461, 'lift': 1.0, 'mean_fwd': 0.03},
            {'group': 3, 'n': 300, 'hit_rate': 0.2469, 'lift': 0.71, 'mean_fwd': -0.016},
        ]
    return {
        'execution_time': '2026-12-05 15:31:28',
        'scoring_date': '2026-12-04',
        'target': {'horizon_days': 126, 'threshold': 0.10},
        'model': {
            'cross_section': {'n_ranked': 173, 'up_share': 0.1},
            'gate': {'passed': gate_passed, 'reason': None if gate_passed else 'auc_ci_lower_at_or_below_threshold'},
            'validation': validation,
        },
        'results': [
            _entry('BBB.DE', 1, 50.0, 2),
            _entry('AAA.DE', 1, 20.456, 1),
            _entry('CCC.DE', 1, 7.0, 3),
            _entry('NOT.DE', 0, 30.0, 100),
            _entry('OUT.DE', 0, 0.5, None),
        ],
    }


def _readme() -> str:
    """Returns a README text with both generated blocks and text around them."""
    up_begin, up_end = block_markers(UP_ETFS_BLOCK)
    metrics_begin, metrics_end = block_markers(MODEL_METRICS_BLOCK)
    return f"# Title\n\n{up_begin}\nold table\n{up_end}\n\nkept text\n\n{metrics_begin}\n{metrics_end}\n\nfooter\n"


def test_the_table_lists_the_up_etfs_by_rank_with_their_names() -> None:
    table = render_up_etfs(_report(), NAMES)
    rows = [line for line in table.splitlines() if line.startswith('| ') and '.DE' in line]
    assert rows == ['| 1 | Alpha World \\| UCITS ETF | AAA.DE | 20.46 |',
                    '| 2 | Beta Bonds UCITS ETF | BBB.DE | 50.00 |',
                    '| 3 |  | CCC.DE | 7.00 |']
    assert table.startswith('3 ETFs are Up out of 173 ranked in the run of 2026-12-05 '
                            'on the closing prices of 2026-12-04.')
    assert 'NOT.DE' not in table and 'OUT.DE' not in table


def test_a_failed_gate_and_an_empty_list_are_stated_without_a_table() -> None:
    assert 'the model gate failed' in render_up_etfs(_report(gate_passed=False))
    empty = _report()
    empty['results'] = [_entry('NOT.DE', 0, 30.0, 1)]
    text = render_up_etfs(empty)
    assert text.startswith('No ETF is Up in the run of 2026-12-05') and '|' not in text


def test_a_report_without_lift_table_is_rendered_as_a_table_of_the_overall_metrics() -> None:
    metrics = render_model_metrics(_report())
    assert '| 0.664 (95% interval 0.636 to 0.710) |' in metrics
    assert '| 89 month-ends from 2019 to 2026 |' in metrics
    assert '| ETFs in the top 10% that gained at least 10% | 44.9%, against 34.6% of all ranked ETFs |' in metrics
    assert '| 126-day return of the top 10% minus all ranked ETFs | +2.7 percentage points |' in metrics
    assert '| Model gate | passed |' in metrics
    assert 'failed (auc_ci_lower_at_or_below_threshold)' in render_model_metrics(_report(gate_passed=False))
    without = _report()
    del without['model']['validation']
    assert render_model_metrics(without) == 'The run of 2026-12-05 published no validation of the model.'
    assert render_lift_charts(_report()) == {}


def test_two_lift_charts_replace_the_table_when_the_report_has_score_groups() -> None:
    metrics = render_model_metrics(_report(groups=True))
    assert f"]({CHART_DIR}/{HIT_RATE_CHART})" in metrics and f"]({CHART_DIR}/{RETURN_CHART})" in metrics
    assert 'In the top group, 45.0% of the ETFs gained at least 10% within 126 trading days.' in metrics
    assert 'In the bottom group it was 24.7%, and among all ranked ETFs 34.6% (the dashed line).' in metrics
    assert 'The axis starts at 20%, not at zero' in metrics
    mean_return = ('The mean return over those 126 trading days was 10.0% in the top group, -1.6% in the bottom '
                   'group and 3.8% for all ranked ETFs.')
    assert mean_return + "\n" in metrics   # no sentence on the best year without that value in the report
    report = _report(groups=True)
    report['model']['validation']['top_group_without_best_year'] = {
        'year': 2020, 'mean_fwd': 0.0573, 'all_mean_fwd': 0.0151}
    assert (mean_return + ' Without 2020, the best year of the top group, its mean return was 5.7%, against 1.5% '
            'for all ranked ETFs.') in render_model_metrics(report)
    assert ('Measured out of sample on 89 month-ends from 2019 to 2026. AUC of the ranking: 0.664 '
            '(95% interval 0.636 to 0.710). Model gate: passed. Recomputed in the run of 2026-12-05.') in metrics
    assert '| Metric | Value |' not in metrics
    # The note on the axis is left out when the axis starts at zero anyway
    low = _report(groups=True)
    low['model']['validation']['score_groups'][-1]['hit_rate'] = 0.054
    assert 'not at zero' not in render_model_metrics(low)


def test_the_charts_draw_one_bar_per_group_and_a_reference_line() -> None:
    charts = render_lift_charts(_report(groups=True))
    assert sorted(charts) == sorted([HIT_RATE_CHART, RETURN_CHART])
    for svg in charts.values():
        ElementTree.fromstring(svg)  # well-formed XML
        assert svg.count('<path class="bar"') == 3
        assert svg.count('<line class="reference"') == 1
        assert 'prefers-color-scheme: dark' in svg and '>All ranked ETFs</text>' in svg
    hit, ret = charts[HIT_RATE_CHART], charts[RETURN_CHART]
    assert '>Share of ETFs that gained at least 10% within 126 trading days</text>' in hit
    assert '>45.0%</text>' in hit and '>24.7%</text>' in hit and '>34.6%</text>' in hit
    assert '>20%</text>' in hit and '>0%</text>' not in hit      # the axis starts below the smallest bar
    assert '>0%</text>' in ret and '>-5%</text>' in ret          # the return axis contains zero
    assert '>10.0%</text>' in ret and '>-1.6%</text>' in ret and '>3.8%</text>' in ret


def test_axis_ticks_enclose_the_values_with_round_steps() -> None:
    assert axis_ticks(24.7, 40.0, include_zero=False) == [20, 25, 30, 35, 40]
    assert axis_ticks(0.9, 10.0, include_zero=True) == [0, 2, 4, 6, 8, 10]
    assert axis_ticks(-3.0, 17.0, include_zero=True) == [-5, 0, 5, 10, 15, 20]
    # A bar chart that does not start at zero keeps a tick below its smallest bar
    assert bar_axis_ticks([25.0, 40.0], 32.0, include_zero=False) == [20, 25, 30, 35, 40]
    assert bar_axis_ticks([1.0, 10.0], 4.0, include_zero=True) == [0, 2, 4, 6, 8, 10]
    # A group far below the others does not pull the axis down to zero
    outlier = [45.8, 43.0, 38.7, 36.0, 34.8, 34.8, 38.5, 39.2, 29.7, 5.4]
    assert lowest_regular_value(outlier) == 29.7
    assert bar_axis_ticks(outlier, 34.6, include_zero=False) == [25, 30, 35, 40, 45, 50]
    assert bar_axis_ticks(outlier, 34.6, include_zero=True) == [0, 10, 20, 30, 40, 50]
    regular = [40.0, 37.4, 35.8, 34.3, 33.2, 31.6, 30.4, 28.7, 29.7, 24.7]
    assert lowest_regular_value(regular) == 24.7
    assert lowest_regular_value([5.4, 30.0, 40.0]) == 5.4    # fewer than four values: the minimum
    # Small values keep a non-negative axis
    assert bar_axis_ticks([3.0, 12.0, 8.0, 9.0], 6.0, include_zero=False) == [2, 4, 6, 8, 10, 12]


def test_a_group_far_below_the_others_is_drawn_as_a_marked_stub() -> None:
    report = _report(groups=True)
    rates = [0.458, 0.430, 0.387, 0.360, 0.348, 0.348, 0.385, 0.392, 0.297, 0.054]
    report['model']['validation']['score_groups'] = [
        {'group': index + 1, 'n': 300, 'hit_rate': rate, 'lift': 1.0, 'mean_fwd': 0.05}
        for index, rate in enumerate(rates)]
    hit = render_lift_charts(report)[HIT_RATE_CHART]
    ElementTree.fromstring(hit)
    assert hit.count('<path class="bar"') == 9 and hit.count('<path class="stub"') == 1
    assert '>45.8%</text>' in hit and '>5.4%</text>' in hit and '>below axis</text>' in hit
    assert '>25%</text>' in hit and '>0%</text>' not in hit and '>20%</text>' not in hit
    metrics = render_model_metrics(report)
    assert ('The axis starts at 25%, not at zero, to make the differences between the groups visible. Group 10 '
            'lies below that start and is drawn as a short, pale bar with its value.') in metrics
    report['model']['validation']['score_groups'][-2]['hit_rate'] = 0.06
    assert ('Groups 9, 10 lie below that start and are drawn as short, pale bars with their values.'
            ) in render_model_metrics(report)


def test_only_the_text_between_the_markers_is_replaced() -> None:
    updated = replace_block(_readme(), UP_ETFS_BLOCK, 'new table\n')
    assert 'old table' not in updated and updated.count('new table') == 1
    assert updated.startswith('# Title\n') and 'kept text' in updated and updated.endswith('footer\n')
    assert replace_block(updated, UP_ETFS_BLOCK, 'new table') == updated
    with pytest.raises(ValueError):
        replace_block('no markers here', UP_ETFS_BLOCK, 'x')


def test_the_readme_and_the_charts_are_written(tmp_path: Path) -> None:
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    assert update_readme(readme, _report(groups=True), NAMES) is True
    text = readme.read_text(encoding='utf-8')
    assert '| 1 | Alpha World \\| UCITS ETF | AAA.DE | 20.46 |' in text
    assert f"]({CHART_DIR}/{HIT_RATE_CHART})" in text
    assert 'old table' not in text and 'kept text' in text
    chart_dir = tmp_path.joinpath(*CHART_DIR.split('/'))
    assert sorted(path.name for path in chart_dir.iterdir()) == sorted([HIT_RATE_CHART, RETURN_CHART])


def test_missing_markers_file_or_a_malformed_report_do_not_stop_the_run(tmp_path: Path,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    plain = tmp_path / 'plain.md'
    plain.write_text('# Title without markers\n', encoding='utf-8')
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    malformed = _report(groups=True)
    malformed['model']['validation']['years'] = ['2019']
    with caplog.at_level(logging.WARNING):
        assert update_readme(plain, _report()) is False
        assert update_readme(tmp_path / 'missing.md', _report()) is False
        assert update_readme(readme, malformed) is False
    assert plain.read_text(encoding='utf-8') == '# Title without markers\n'
    assert readme.read_text(encoding='utf-8') == _readme()
    assert sorted(path.name for path in tmp_path.iterdir()) == ['README.md', 'plain.md']
    assert len([r for r in caplog.records if 'were not updated' in r.message]) == 3


def test_instrument_names_are_read_from_the_t7_dump(tmp_path: Path) -> None:
    dump = tmp_path / 't7.csv'
    dump.write_text("Market:;XETR\nDate Last Update:;07.12.2026\n"
                    "Product Status;Instrument;ISIN;Mnemonic;Instrument Type\n"
                    "Active;iShares Core S&P 500 UCITS ETF;IE00B5BMR087;sxr8 ;ETF\n"
                    "Active;No Mnemonic AG;DE0000000000;;CS\n", encoding='utf-8')
    assert load_instrument_names(dump) == {'SXR8.DE': 'iShares Core S&P 500 UCITS ETF'}
    assert load_instrument_names(tmp_path / 'missing.csv') == {}
    headless = tmp_path / 'headless.csv'
    headless.write_text("a;b\n1;2\n", encoding='utf-8')
    assert load_instrument_names(headless) == {}


def test_the_batch_run_updates_the_readme_only_with_the_option(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    prices = ohlc_panel(n_etfs=40, n_days=1300, seed=3)
    save_price_panel(prices, tmp_path / 'cache')
    monkeypatch.setattr(main, 'load_universe', lambda: list(prices.close.columns))
    monkeypatch.setattr(main, 'load_instrument_names', lambda: {})
    readme = tmp_path / 'README.md'
    readme.write_text(_readme(), encoding='utf-8')
    arguments = ['--price-cache', str(tmp_path / 'cache'), '--output', str(tmp_path / 'out' / 'report.json')]

    assert main.main(arguments) == 0
    assert readme.read_text(encoding='utf-8') == _readme()

    assert main.main(arguments + ['--readme', str(readme)]) == 0
    text = readme.read_text(encoding='utf-8')
    assert 'old table' not in text and 'kept text' in text and 'in the run of ' in text
