from quantlab import report


def test_readme_and_chart_match_the_saved_results():
    text = report.README.read_text(encoding="utf-8")
    assert report.render(text) == text, "run: uv run python -m quantlab.report"
    assert report.CHART.read_text(encoding="utf-8") == report.chart()
