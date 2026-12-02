"""Configuration settings for DataPilot AI Analyst Agent."""

from pathlib import Path

# Base paths (relative to workspace root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = BASE_DIR / "exports"

# Ensure runtime directories exist safely
DATA_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)

APP_NAME = "DataPilot AI Analyst Agent"
VERSION = "0.1.0"
