"""让 `python3 -m pytest` 在项目根目录直接可跑（无需 pip install -e .）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
