import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
FORBIDDEN_KEYS = {"text", "class2_examples_test", "rating_leak_examples"}
FORBIDDEN_SECRET_TOKENS = ("KGAT_", "KAGGLE_KEY=", "kaggle_api_token")
FORBIDDEN_DOC_MARKERS = (
    "/Users/",
    "Desktop/NLP",
    "/tmp/",
    "KGAT_",
    "kaggle_api_token",
    "stepandem",
)
FORBIDDEN_TRACKED_DIRS = {"data", "hf", ".kaggle", ".superpowers", "weights"}
FORBIDDEN_TRACKED_SUFFIXES = {".pt", ".bin", ".safetensors", ".onnx"}
FORBIDDEN_TRACKED_NAMES = {"kaggle.json", "kaggle_api_token"}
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


def _contains_test_path(value, parent_key=""):
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key).lower()
            if key_text == "test_paths" or re.search(r"(?:^|[_\W])test(?:s)?(?:$|[_\W])", key_text):
                return True
            if _contains_test_path(item, key_text):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_test_path(item, parent_key) for item in value)
    if isinstance(value, str):
        parts = [part for part in re.split(r"[\\/]+", value.lower()) if part]
        if any(part in {"test", "tests"} for part in parts[:-1]):
            return True
        if parts and parts[-1].endswith((".csv", ".npy", ".npz", ".json", ".yaml", ".yml")) and "test" in parts[-1]:
            return True
        return "10_sc_test" in value.lower()
    return False


def test_phase4_search_config_has_no_test_paths():
    config_path = ROOT / "configs" / "phase4_search.yaml"
    text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(text)

    assert "test_paths" not in text
    assert not _contains_test_path(config), (
        "configs/phase4_search.yaml must not contain test paths or test split keys"
    )
    assert "10_sc_test" not in text
    assert "results/logits" in text
    assert "data" in config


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


def _tracked_files():
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("git is unavailable; skipping tracked-file guard")
    result = subprocess.run(
        [git, "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [
        Path(item)
        for item in result.stdout.decode("utf-8").split("\0")
        if item
    ]


def test_raw_data_and_weights_are_gitignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/" in ignore
    assert "*.pt" in ignore
    assert "*.bin" in ignore
    assert "*.safetensors" in ignore


def test_raw_data_and_weights_are_not_tracked():
    offenders = []
    for relative in _tracked_files():
        if set(relative.parts) & FORBIDDEN_TRACKED_DIRS:
            offenders.append(str(relative))
        elif relative.suffix.lower() in FORBIDDEN_TRACKED_SUFFIXES:
            offenders.append(str(relative))
        elif relative.name in FORBIDDEN_TRACKED_NAMES:
            offenders.append(str(relative))

    assert not offenders, f"raw data or weight files are tracked: {offenders}"


def test_public_docs_do_not_expose_local_absolute_paths():
    docs = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    docs.append(METRICS_DIR / "experiment_log.csv")
    offenders = []
    for path in docs:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for marker in FORBIDDEN_DOC_MARKERS:
            if marker in text:
                offenders.append(f"{path.relative_to(ROOT)}: {marker}")

    assert not offenders, f"local paths or secrets in public docs: {offenders}"


def test_tracked_superpowers_content_has_no_secrets():
    leaks = []
    for relative in _tracked_files():
        if ".superpowers" not in relative.parts:
            continue
        text = (ROOT / relative).read_text(errors="ignore")
        for token in FORBIDDEN_SECRET_TOKENS:
            if token in text:
                leaks.append(f"{relative}: {token}")

    assert not leaks, f"secret-like tokens in tracked .superpowers: {leaks}"
