#!/usr/bin/env python3
"""Open the To-do demo window: uv run python ui/todo_app.py [--model KEY] [--glass clear|white] [--browser]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import main

if __name__ == "__main__":
    sys.exit(main(["--app", "todo", *sys.argv[1:]]))
