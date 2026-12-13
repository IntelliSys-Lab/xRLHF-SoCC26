"""Run a candidate program against test cases in a forked process.

The test process is forked so it starts with VERL's test runner already imported (a fresh
interpreter needs ~6 s to import it). Fork-based contexts that re-run the parent's main module
(``forkserver``, ``spawn``) are worse inside a Ray worker, whose main module is Ray's.

``filelock`` (used by Hugging Face libraries in the same process) refuses ``os.fork`` while some
thread is changing a lock's descriptor ownership, raising "os.fork is unsafe while filelock is
changing descriptor ownership". That state lasts microseconds, so the fork is retried.
"""

from __future__ import annotations

import multiprocessing
import time

_FORK_RETRIES = 200
_FORK_BACKOFF_S = 0.01


def _test_runner():
    from verl.utils.reward_score.prime_code.testing_util import run_test

    return run_test


def _child(in_outs, code, timeout, conn) -> None:
    try:
        res, _ = _test_runner()(in_outs, test=code, debug=False, timeout=timeout)
        conn.send(list(res))
    except BaseException:  # noqa: BLE001 - any failure of the candidate program is a failed test
        conn.send([])
    finally:
        conn.close()


def _start(proc) -> None:
    for attempt in range(_FORK_RETRIES):
        try:
            proc.start()
            return
        except RuntimeError as exc:
            if "unsafe" not in str(exc) or attempt == _FORK_RETRIES - 1:
                raise
            time.sleep(_FORK_BACKOFF_S)


def run_tests(in_outs: dict, code: str, timeout: int, total_timeout: float) -> list:
    """Per-test results of ``code`` (True = passed); [] if the process died or ran out of time."""
    _test_runner()  # import in the parent, once
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(in_outs, code, timeout, send), daemon=True)
    try:
        _start(proc)
    except RuntimeError:
        send.close()
        recv.close()
        return []
    send.close()
    result: list = []
    try:
        if recv.poll(total_timeout):
            result = recv.recv()
    except (EOFError, OSError):  # the test process died without reporting (e.g. killed on timeout)
        result = []
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(1)
        recv.close()
    return result
