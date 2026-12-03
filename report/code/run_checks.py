"""Run every check module in checks/ and exit with status 1 if any check fails.

Usage:  python run_checks.py            (all parts)
        python run_checks.py part1      (only checks/check_part1.py)
"""

import glob
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)  # also works under "python -I"

from checks import _harness  # noqa: E402


def main(argv):
    wanted = set(argv[1:])
    for path in sorted(glob.glob(os.path.join(HERE, "checks", "check_*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if wanted and name.replace("check_", "") not in wanted:
            continue
        importlib.import_module("checks." + name)
    if not _harness.REGISTRY:
        raise SystemExit("no matching checks")
    return 1 if _harness.run() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
