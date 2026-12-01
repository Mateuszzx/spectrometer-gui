"""Console launcher for the Thunder Optics Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    from streamlit.web import cli as stcli

    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.headless", "true"]
    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()
