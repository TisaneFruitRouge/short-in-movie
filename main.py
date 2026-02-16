"""Short in Movie — Scene Extractor

Tkinter application that finds scenes from a YouTube short within a full movie
and extracts them as separate MP4 files.
"""

import sys
from pathlib import Path

# Ensure project root is on the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.gui import MainWindow


def main() -> None:
    app = MainWindow()
    app.run()


if __name__ == "__main__":
    main()
