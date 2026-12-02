import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FORBIDDEN_KEYS = {"text", "class2_examples_test", "rating_leak_examples"}
FORBIDDEN_SECRET_TOKENS = ("KGAT_", "KAGGLE_KEY=", "kaggle_api_token")
SCAN_SKIP_DIRS = {
    ".git",
    ".venv",
    "data",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".superpowers",
    ".kaggle",
    "hf",
    "build",
}
SCAN_SKIP_SUFFIXES = {".pyc", ".pt", ".bin", ".safetensors", ".npy", ".onnx"}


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


def _iter_scan_paths():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        relative = path.relative_to(ROOT)
        if set(relative.parts) & SCAN_SKIP_DIRS:
            continue
        if path.suffix.lower() in SCAN_SKIP_SUFFIXES:
            continue
        yield path


def test_no_kaggle_secret_is_tracked():
    leaks = []
    for path in _iter_scan_paths():
        text = path.read_text(errors="ignore")
        for token in FORBIDDEN_SECRET_TOKENS:
            if token in text:
                leaks.append(f"{path.relative_to(ROOT)}: {token}")

    assert not leaks, f"secret-like tokens found: {leaks}"


def test_raw_data_and_weights_are_gitignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in ignore
    assert "*.pt" in ignore
    assert "*.bin" in ignore
    assert "*.safetensors" in ignore


def test_public_docs_do_not_expose_local_absolute_paths():
    docs = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    offenders = []
    for path in docs:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for marker in ("/Users/", "Desktop/NLP"):
            if marker in text:
                offenders.append(f"{path.relative_to(ROOT)}: {marker}")

    assert not offenders, f"local absolute paths in public docs: {offenders}"
