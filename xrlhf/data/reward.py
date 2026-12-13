"""Rule rewards for ``reward.custom_reward_function.path``.

GSM8K uses VERL's own scorer. LiveCodeBench runs the hidden tests with VERL's ``prime_code``
test runner in a forked process with a timeout.
"""

from __future__ import annotations

import base64
import json
import pickle
import zlib


def livecodebench_score(solution_str: str, packed_tests: str, timeout: int = 6, total_timeout: float = 60.0) -> float:
    """1.0 if the last ```python block passes every test, else 0.0."""
    from xrlhf.data.code_exec import run_tests

    if "```python" not in solution_str:
        return 0.0
    code = solution_str.split("```python")[-1].split("```")[0]
    try:
        in_outs = json.loads(pickle.loads(zlib.decompress(base64.b64decode(packed_tests.encode()))))
    except Exception:
        in_outs = json.loads(packed_tests)
    limit = min(total_timeout, (timeout + 1) * len(in_outs["inputs"]) + 5)
    result = run_tests(in_outs, code, timeout, limit)
    return 1.0 if result and all(r is True for r in result) else 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    if data_source == "openai/gsm8k":
        from verl.utils.reward_score import gsm8k

        return float(gsm8k.compute_score(solution_str, ground_truth))
    if data_source.startswith("livecodebench/"):
        return livecodebench_score(solution_str, ground_truth)
    raise NotImplementedError(f"no xRLHF reward for {data_source}")
