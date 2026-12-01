"""Launch ShapeSpro.

    python ShapeSpro.py            desktop app window (Microsoft Edge app mode)
    python ShapeSpro.py --server   server only; open the printed URL in any browser
"""
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shapespro.__main__ import main  # noqa: E402

if __name__ == "__main__":
    multiprocessing.freeze_support()      # study workers are spawned processes; needed in the installed .exe
    main()
