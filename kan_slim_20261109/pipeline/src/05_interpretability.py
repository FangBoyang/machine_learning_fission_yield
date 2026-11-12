"""Command-line entry point; usable from any working directory."""
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[2] / '.cache/matplotlib'))
from interpretability.runner import main

if __name__ == '__main__':
    main()
