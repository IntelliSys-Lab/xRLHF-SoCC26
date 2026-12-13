"""Write VERL-format parquet files for GSM8K and LiveCodeBench.

    python -m xrlhf.data.prepare --dataset gsm8k --out ~/data/gsm8k [--max_train 1280]
    python -m xrlhf.data.prepare --dataset livecodebench --out ~/data/livecodebench

Every row carries ``extra_info.index`` (stable prompt identity for the length predictor) and,
where the dataset has one, ``extra_info.answer`` (a reference solution whose token count is
the first-epoch length estimate).

GSM8K follows VERL's ``examples/data_preprocess/gsm8k.py``. LiveCodeBench follows the prompt
template of the paper's code and splits by contest date.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import re
import zlib

GSM8K_INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'
LCB_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
    "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it "
    "reads the inputs, runs the algorithm and writes output to STDOUT.```python\n# YOUR CODE HERE\n```"
)


def _row(data_source, question, ground_truth, split, index, ability, answer=None):
    extra = {"split": split, "index": index}
    if answer:
        extra["answer"] = answer
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": question}],
        "ability": ability,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra,
    }


def gsm8k():
    import datasets

    data = datasets.load_dataset("openai/gsm8k", "main")
    out = {}
    for split in ("train", "test"):
        rows = []
        for i, ex in enumerate(data[split]):
            solution = re.search(r"#### (\-?[0-9\.\,]+)", ex["answer"]).group(1).replace(",", "")
            rows.append(
                _row("openai/gsm8k", ex["question"] + " " + GSM8K_INSTRUCTION, solution, split, i, "math", ex["answer"])
            )
        out[split] = rows
    return out


LCB_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")


def _lcb_rows(files=LCB_FILES):
    """Rows of livecodebench/code_generation_lite, read from its raw JSONL files (datasets >= 4 no
    longer runs the repository's loading script)."""
    from huggingface_hub import hf_hub_download

    for name in files:
        path = hf_hub_download("livecodebench/code_generation_lite", name, repo_type="dataset")
        with open(path) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _select_tests(public: list, private: list, max_tests: int, max_case_chars: int, max_total_chars: int) -> list:
    """Public tests first, then private ones, up to ``max_tests`` cases and ``max_total_chars``
    of input + output; a case larger than ``max_case_chars`` is skipped. Some LiveCodeBench
    cases carry megabytes of input, which every sample would otherwise carry through training."""
    chosen, total = [], 0
    for case in public + private:
        size = len(case["input"]) + len(case["output"])
        if size > max_case_chars:
            continue
        if len(chosen) >= max_tests or total + size > max_total_chars:
            break
        chosen.append(case)
        total += size
    return chosen


def livecodebench(
    split_date: str = "2024-08-01",
    max_tests: int = 20,
    max_case_chars: int = 100_000,
    max_total_chars: int = 400_000,
):
    """Problems before ``split_date`` train, the rest test. Each problem keeps at most
    ``max_tests`` small tests (``_select_tests``), which bounds the reward's run time and the
    size of every sample. Problems left with no test are dropped."""
    out = {"train": [], "test": []}
    for ex in _lcb_rows():
        question = (
            "You will be given a question (problem specification) and will generate a correct Python program that "
            f"matches the specification and passes all tests.\n\nQuestion: {ex['question_content']}\n\n"
        )
        if ex["starter_code"]:
            question += (
                "You will use the following starter code to write the solution to the problem and enclose your code "
                f"within delimiters.\n```python\n{ex['starter_code']}\n```"
            )
        else:
            question += LCB_STDIN
        public = json.loads(ex["public_test_cases"])
        try:
            private = json.loads(ex["private_test_cases"])
        except Exception:
            private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(ex["private_test_cases"].encode()))))
        cases = _select_tests(public, private, max_tests, max_case_chars, max_total_chars)
        if not cases:
            continue
        metadata = json.loads(ex["metadata"])
        tests = {
            "inputs": [t["input"] for t in cases],
            "outputs": [t["output"] for t in cases],
            "fn_name": metadata.get("func_name"),
        }
        packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()
        split = "train" if ex["contest_date"] < split_date else "test"
        out[split].append(_row("livecodebench/code_generation_lite", question, packed, split, len(out[split]), "code"))
    return out


BUILDERS = {"gsm8k": gsm8k, "livecodebench": livecodebench}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_train", type=int, default=None, help="keep only the first N training rows")
    args = parser.parse_args()

    import pandas as pd

    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    splits = BUILDERS[args.dataset]()
    if args.max_train:
        splits["train"] = splits["train"][: args.max_train]
    for split, rows in splits.items():
        path = os.path.join(out_dir, f"{split}.parquet")
        pd.DataFrame(rows).to_parquet(path)
        print(f"{split}: {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
