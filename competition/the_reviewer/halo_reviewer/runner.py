"""Execute a corpus function's unit tests against a candidate code version.

The injector uses this to verify mutations: a mutation only counts as a real
bug if the original code passes every test and the mutated code fails at
least one. Tests are plain ``assert`` statements stored as strings in the
corpus, executed in a fresh namespace so versions never leak state.

Mutated code can loop forever (e.g. a negated ``while`` condition), so every
execution runs under a hard wall-clock timeout via SIGALRM. A timeout counts
as a failure: for mutated code that still means "behavior changed"; the
clean corpus is hand-written and fast, so it never trips the limit.
"""

from __future__ import annotations

import signal

TIMEOUT_SECONDS = 2.0


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def _exec_with_timeout(source: str, namespace: dict) -> None:
    """Exec ``source`` in ``namespace`` with a SIGALRM wall-clock limit.

    Only usable from the main thread (signal restriction); the dataset
    builder and tests are single-threaded CLI work, so this holds.
    """
    previous = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT_SECONDS)
    try:
        exec(compile(source, "<candidate>", "exec"), namespace)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def run_tests(code: str, tests: list[str]) -> tuple[int, int]:
    """Run ``tests`` against ``code``; return (passed, failed).

    A test fails if executing it raises anything (AssertionError, an
    exception from the code under test, or the execution timeout). If the
    code itself fails to execute, every test counts as failed.
    """
    namespace: dict = {}
    try:
        _exec_with_timeout(code, namespace)
    except Exception:
        return 0, len(tests)
    passed = failed = 0
    for test in tests:
        try:
            _exec_with_timeout(test, dict(namespace))
            passed += 1
        except Exception:
            failed += 1
    return passed, failed


def passes_all(code: str, tests: list[str]) -> bool:
    passed, failed = run_tests(code, tests)
    return failed == 0 and passed == len(tests)


def kills_a_test(code: str, tests: list[str]) -> bool:
    """True when ``code`` fails at least one test (behavior changed)."""
    _, failed = run_tests(code, tests)
    return failed > 0
