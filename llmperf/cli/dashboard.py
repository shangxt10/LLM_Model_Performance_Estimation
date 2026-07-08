"""Launcher for the llmperf streamlit dashboard.

Exposed as the `llmperf-dashboard` console script. Resolves the installed
location of `llmperf/dashboards/app.py` and hands it off to streamlit via
its Python API — works regardless of where pip installed the package.

Forward extra CLI args (e.g. `--server.port 8600`) to streamlit.
"""

from __future__ import annotations

import sys
from importlib.resources import files


def main() -> None:
    # Locate the installed dashboard entry file
    app_path = files("llmperf.dashboards") / "app.py"
    app_str = str(app_path)

    # Defer streamlit import — heavy
    from streamlit.web import cli as stcli

    # Build streamlit's argv: streamlit run <app.py> [user args...]
    sys.argv = ["streamlit", "run", app_str, *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
