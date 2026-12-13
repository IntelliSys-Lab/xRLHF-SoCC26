"""Profile one rollout actor and write the performance profile used by actor scaling.

Runs vLLM offline on the actor's GPUs (same model, tensor-parallel size and memory settings as
the rollout actors) with dummy batches, as the paper does before training:

* decode: for each batch size B and prompt length L, generate T tokens per sequence
  (ignore_eos); the time per decode iteration at B running sequences and their summed context
  is one sample for ``DecodeModel.fit``. Several prompt lengths are needed: with one, the
  summed context is proportional to B and the context term cannot be fitted;
* prefill: prompt-only requests (max_tokens=1) give prefill tokens per second.

Combinations whose KV cache would not fit in the engine (they would be preempted) are skipped.
Weight-sync times are measured during training.

    CUDA_VISIBLE_DEVICES=2,3 python scripts/profile_actors.py --model Qwen/Qwen2.5-3B-Instruct \
        --tp 2 --out ~/xrlhf/profiles/qwen2.5-3b-tp2.json
"""

from __future__ import annotations

import argparse
import json
import os
import time

from xrlhf.scheduler.profile import DecodeModel, PerfProfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--max_model_len", type=int, default=None, help="default: longest prompt + decode_tokens")
    parser.add_argument("--prompt_lens", default="200,1500,3000")
    parser.add_argument("--decode_tokens", type=int, default=256)
    parser.add_argument("--batch_sizes", default="1,8,32,64,128,256")
    parser.add_argument(
        "--max_ctx_tokens", type=int, default=0, help="KV tokens the engine holds, if it cannot be read (0: unknown)"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    prompt_lens = [int(x) for x in args.prompt_lens.split(",")]
    max_model_len = args.max_model_len or max(prompt_lens) + args.decode_tokens + 16
    t0 = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_model_len=max_model_len,
        enable_prefix_caching=False,
    )
    init_s = time.time() - t0
    kv_tokens = None
    try:
        cache = llm.llm_engine.vllm_config.cache_config
        kv_tokens = int(cache.num_gpu_blocks * cache.block_size)
    except Exception as exc:  # noqa: BLE001 - only used to skip oversized batches
        # the engine core runs in another process; its block count may not reach the front end
        print(f"KV capacity not readable here ({exc!r})")
    if args.max_ctx_tokens > 0:
        kv_tokens = args.max_ctx_tokens if not kv_tokens else min(kv_tokens, args.max_ctx_tokens)
    print(f"engine up in {init_s:.1f}s, KV capacity used for skipping: {kv_tokens} tokens")

    def prompts(batch: int, length: int, salt: int):
        # distinct token ids per sequence so nothing is shared between requests
        return [TokensPrompt(prompt_token_ids=[(salt * 7919 + b * 131 + i) % 20000 + 100 for i in range(length)]) for b in range(batch)]

    # warm-up
    llm.generate(prompts(4, prompt_lens[0], 0), SamplingParams(max_tokens=16, ignore_eos=True), use_tqdm=False)

    samples = []
    prefill_rates = []
    salt = 0
    for prompt_len in prompt_lens:
        for batch in (int(x) for x in args.batch_sizes.split(",")):
            batch = min(batch, args.max_num_seqs)
            if kv_tokens is not None and batch * (prompt_len + args.decode_tokens) > 0.9 * kv_tokens:
                print(f"L={prompt_len:5d} B={batch:4d} skipped: KV cache too small")
                continue
            salt += 1
            # prefill only
            start = time.time()
            llm.generate(prompts(batch, prompt_len, 1000 + salt), SamplingParams(max_tokens=1), use_tqdm=False)
            prefill_s = time.time() - start
            prefill_rates.append(batch * prompt_len / prefill_s)
            # prefill + decode; subtract the prefill time measured above
            start = time.time()
            llm.generate(
                prompts(batch, prompt_len, 2000 + salt),
                SamplingParams(max_tokens=args.decode_tokens, ignore_eos=True),
                use_tqdm=False,
            )
            decode_s = max(time.time() - start - prefill_s, 1e-6)
            per_iter = decode_s / args.decode_tokens
            mean_ctx = batch * (prompt_len + args.decode_tokens / 2)
            samples.append((batch, mean_ctx, per_iter))
            print(f"L={prompt_len:5d} B={batch:4d} prefill {prefill_s:.3f}s decode/iter {per_iter * 1000:.2f}ms")

    decode = DecodeModel.fit(
        samples,
        max_num_seqs=args.max_num_seqs,
        prefill_tokens_per_s=sorted(prefill_rates)[len(prefill_rates) // 2],
    )
    profile = PerfProfile(decode=decode)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    profile.save(args.out)
    with open(args.out + ".samples.json", "w") as f:
        json.dump({"samples": samples, "prefill_tokens_per_s": prefill_rates, "init_s": init_s}, f, indent=2)
    print(json.dumps(profile.to_dict(), indent=2))


if __name__ == "__main__":
    main()
