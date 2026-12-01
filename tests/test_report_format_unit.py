from hive.report_format import NOT_AVAILABLE, metric


def test_missing_metric_renders_not_available():
    assert metric({}, "x", ".2f") == NOT_AVAILABLE
    assert metric({"x": None}, "x", ".2f") == NOT_AVAILABLE


def test_zero_is_a_measurement():
    assert metric({"x": 0}, "x", ".2f") == "0.00"
    assert metric({"x": 1234}, "x", ",") == "1,234"
