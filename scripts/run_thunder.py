"""Open the Thunder Optics capture screen. ``uv run spectro-thunder`` calls the same entry point."""

from thunder_gui.launch import main

if __name__ == "__main__":
    raise SystemExit(main())
