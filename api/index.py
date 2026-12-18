import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WEBAPP_DIR = ROOT_DIR / "cookbook" / "01-ai-agents-for-medical-diagnostics" / "Webapp"
SRC_DIR = ROOT_DIR / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(WEBAPP_DIR))

from main import app
