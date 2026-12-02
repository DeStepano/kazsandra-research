import json
from pathlib import Path

METRICS_DIR = Path(__file__).resolve().parents[1] / "results" / "metrics"
FORBIDDEN_KEYS = {"text", "class2_examples_test", "rating_leak_examples"}


def _keys(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield key
            yield from _keys(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _keys(value)


def test_metrics_json_contains_no_raw_review_text_keys():
    offenders = {}
    for path in sorted(METRICS_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        found = sorted(FORBIDDEN_KEYS.intersection(_keys(payload)))
        if found:
            offenders[path.name] = found

    assert not offenders, f"raw-text keys found in committed metrics: {offenders}"


def test_text_bearing_eda_summary_is_not_committed():
    assert not (METRICS_DIR / "eda_summary.json").exists()
