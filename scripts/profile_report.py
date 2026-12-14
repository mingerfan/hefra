#!/usr/bin/env python3
"""Source checkout entry point; also works with plain Python outside the editable venv."""

from pathlib import Path
import runpy


_report = runpy.run_path(str(Path(__file__).resolve().parents[1] / "python-core/_native/profile_report.py"))
read_trace = _report["read_trace"]
summarize = _report["summarize"]
merge = _report["merge"]
intersection = _report["intersection"]
subtract = _report["subtract"]
write_html = _report["write_html"]
HTML = _report["HTML"]

if __name__ == "__main__":
    _report["main"]()
