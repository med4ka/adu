"""Make the package importable without installing it.

Without this file, `python -m unittest discover -s tests` run from a fresh clone
fails with ModuleNotFoundError: adu, because src/ is not on sys.path until the
package is pip-installed. CI installs the package, a contributor does not.

Adding src/ and the repo root here means one command works in both places, and
the scripts import each other without a PYTHONPATH prefix on Windows.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT / "src"), str(ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
