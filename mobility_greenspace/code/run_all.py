"""Run the complete main-text reproduction pipeline in order."""

from __future__ import annotations

import importlib
import time

SCRIPTS = [
    "Figure1",
    "Table1",
    "Figure2",
    "Figure3",
    "Table2",
]


def main() -> None:
    t0 = time.time()
    for name in SCRIPTS:
        print(f"\n{'=' * 70}\nRunning {name}...\n{'=' * 70}")
        t1 = time.time()
        mod = importlib.import_module(name)
        mod.main()
        print(f"Finished {name} in {time.time() - t1:.1f}s")
    print(f"\nAll main-text analyses completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
