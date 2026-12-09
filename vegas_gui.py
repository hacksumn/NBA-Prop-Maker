"""Compatibility entry point for the retired Streamlit console."""
from scripts.dashboard_server import main

if __name__ == "__main__":
    raise SystemExit(main())
