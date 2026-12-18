"""Memory and time of one policy-gradient backward pass on a local model, in a fresh process.

Loads the model, adds the LoRA adapters of the training setup, caps the MLX buffer cache and runs the
gradient of one synthetic episode: ``--tokens`` of context in which the last ``--actions-per-turn``
tokens of each of ``--turns`` equal stretches are action tokens. Token ids are random: memory depends
on the shape of the episode, not on its text. Prints one JSON line.

``peak_footprint_bytes`` is the largest physical footprint of this process as macOS accounts it (model
load included), the number to hold against a RAM budget. Seconds are PROVISIONAL unless the machine is
quiet. Run it as its own process: the footprint is a lifetime maximum.

    uv run python scripts/bench_backward.py --tokens 1280 --actions-per-turn 128
"""

from __future__ import annotations

import argparse
import json
import random
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen25-coder-0.5b")
    ap.add_argument("--tokens", type=int, default=1280)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--actions-per-turn", type=int, default=128)
    ap.add_argument("--lora-layers", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--cache-limit-mb", type=int, default=0, help="MLX buffer cache cap; -1 keeps MLX's default")
    ap.add_argument("--repeat", type=int, default=1, help="backward passes to run (the time is their mean)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stretch = args.tokens // args.turns
    if not 0 < args.actions_per_turn < stretch:
        ap.error("--actions-per-turn must be positive and smaller than tokens / turns")

    import mlx.core as mx

    from duckgym.agents.mlx_agent import MlxPolicy
    from duckgym.agents.models import fetch_model, get_model
    from duckgym.memory import limit_mlx_cache, max_rss_bytes, peak_footprint_bytes
    from duckgym.train import grpo
    from duckgym.train.rollout import Rollout

    if args.cache_limit_mb >= 0:
        limit_mlx_cache(args.cache_limit_mb * 1024 * 1024)
    policy = MlxPolicy.load(fetch_model(get_model(args.model)))
    trainable = grpo.attach_lora(policy.model, layers=args.lora_layers, rank=args.lora_rank)
    model = grpo.LmReplay(policy.model)
    after_load = peak_footprint_bytes()

    rng = random.Random(args.seed)
    tokens = [rng.randrange(1000, 50000) for _ in range(args.tokens)]
    mask = [False] * args.tokens
    for turn in range(1, args.turns + 1):
        mask[turn * stretch - args.actions_per_turn:turn * stretch] = [True] * args.actions_per_turn
    episode = Rollout("bench", tokens, mask, 1.0, {}, None)

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(args.repeat):
        loss, grads, used = grpo.accumulate_gradients(model, [episode], [1.0])
    seconds = (time.perf_counter() - t0) / args.repeat
    print(json.dumps({
        "model": args.model, "tokens": args.tokens, "action_tokens": sum(mask), "trainable_parameters": trainable,
        "lora_layers": args.lora_layers, "lora_rank": args.lora_rank, "cache_limit_mb": args.cache_limit_mb,
        "head_frozen": model.head_is_frozen(), "backward_passes": used * args.repeat, "loss": round(loss, 4),
        "peak_footprint_bytes": peak_footprint_bytes(), "footprint_after_load_bytes": after_load,
        "mlx_peak_bytes": mx.get_peak_memory(), "max_rss_bytes": max_rss_bytes(),
        "seconds_per_backward": round(seconds, 3), "timing": "PROVISIONAL unless the machine is quiet",
    }))


if __name__ == "__main__":
    main()
