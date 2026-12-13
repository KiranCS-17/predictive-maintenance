"""
Frontend tests: run the Streamlit app headless with streamlit.testing.AppTest, fill in the form and check the answer.

Run from the repository root: python frontend/test_frontend.py   (exit code 1 if any check fails)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent / "streamlit_app.py"
REPORT_FILE = Path(__file__).resolve().parents[1] / "artifacts" / "frontend_test_report.txt"
os.environ.pop("BACKEND_URL", None)   # embedded backend: no server needed for the test


def submit(rpm: float, fuel: float) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.number_input(key="Engine rpm").set_value(rpm)
    at.number_input(key="Fuel pressure").set_value(fuel)
    at.button[0].click().run()
    return at


def main() -> int:
    results: list[tuple[str, bool, str]] = []

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    results.append(("App renders without exceptions, six inputs and a submit button",
                    not at.exception and len(at.number_input) == 6 and len(at.button) == 1,
                    f"{len(at.number_input)} inputs"))

    at = submit(450.0, 6.19)
    text = at.error[0].value if at.error else ""
    results.append(("Slow engine (450 rpm) shows '1 - Maintenance recommended'",
                    text.startswith("1 - Maintenance recommended"), text))

    at = submit(1000.0, 3.0)
    text = at.success[0].value if at.success else ""
    results.append(("1000 rpm with fuel pressure 3.0 shows '0 - Operating normally'",
                    text.startswith("0 - Operating normally"), text))

    lines = [f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in results]
    passed = sum(ok for _, ok, _ in results)
    lines.append(f"\n{passed}/{len(results)} frontend checks passed")
    print("\n".join(lines))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
