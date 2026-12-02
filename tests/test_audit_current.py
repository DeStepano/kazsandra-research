import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = REPO_ROOT / "results" / "metrics" / "audit_current.json"

FROZEN_TUNED_MACRO_F1 = {
    "base": 0.40191273914477454,
    "all6": 0.41629605926860264,
    "best_by_valid": 0.4125037022429098,
}


def test_audit_current_reproduces_frozen_metrics():
    subprocess.run(
        [sys.executable, "scripts/audit_current.py"],
        check=True,
        cwd=REPO_ROOT,
    )

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    for name, expected in FROZEN_TUNED_MACRO_F1.items():
        assert audit[name]["test_tuned"]["macro_f1"] == pytest.approx(
            expected, abs=1e-9
        )
