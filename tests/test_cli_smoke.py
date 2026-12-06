import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_run_produces_report(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "bondengine", "run", "--data", str(ROOT / "data/sample"), "--out", str(out),
                        "--selfcheck", "30", "--bench", "300", "--scenarios", "5"],
                       capture_output=True, text=True, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""})
    assert r.returncode == 0, r.stderr + r.stdout
    rep = json.loads((out / "report.json").read_text())
    assert len(rep["valuations"]) == 10 and len(rep["quotes_rejected"]) == 6
    assert rep["invariants"]["float_parity_max_abs"] < 1e-8
    assert rep["elasticity"]["fit"]["eta"] > 0
