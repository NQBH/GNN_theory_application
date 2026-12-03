"""A minimal registry for numerical checks.

Each check is a function returning (ok, detail).  It is registered with the
label of the report statement it supports, so that a FAIL points to a
definite place in the text.
"""

import time
import traceback

REGISTRY = []


def check(label, title):
    def deco(fn):
        REGISTRY.append((label, title, fn))
        return fn

    return deco


def run(registry=None):
    """Run every registered check; print one line per check; return #failures."""
    registry = REGISTRY if registry is None else registry
    failures = 0
    for label, title, fn in registry:
        start = time.perf_counter()
        try:
            ok, detail = fn()
        except Exception:  # a crashing check is a failing check
            ok, detail = False, traceback.format_exc(limit=3)
        elapsed = time.perf_counter() - start
        failures += 0 if ok else 1
        status = "PASS" if ok else "FAIL"
        print(f"{status}  [{label}]  {title}  ({elapsed:.2f}s)")
        print(f"      {detail}")
    print("-" * 72)
    print(f"{len(registry) - failures} passed, {failures} failed, {len(registry)} checks")
    return failures
