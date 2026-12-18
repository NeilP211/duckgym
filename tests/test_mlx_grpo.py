"""The policy-gradient kernel on a real 4-bit model with LoRA adapters (Apple silicon, cached weights
and base databases; run locally). Numbers are printed past pytest's capture so a plain run shows them."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.mlx, pytest.mark.data]

MODEL = "qwen25-coder-0.5b"
CAP = 1280
RAM_LIMIT = 3.0e9


@pytest.fixture(scope="module")
def policy():
    """The training setup: the frozen 4-bit model with LoRA (rank 8, scale 16) on its last 8 blocks."""
    pytest.importorskip("mlx.core")
    from duckgym.agents.mlx_agent import MlxPolicy
    from duckgym.agents.models import fetch_model, get_model
    from duckgym.memory import limit_mlx_cache
    from duckgym.train.grpo import attach_lora

    previous = limit_mlx_cache(0)  # as the trainer runs: freed buffers are returned, not cached
    p = MlxPolicy.load(fetch_model(get_model(MODEL)))
    p.trainable = attach_lora(p.model, layers=8, rank=8, scale=16.0)
    yield p
    limit_mlx_cache(previous)


@pytest.fixture(scope="module")
def rollouts(policy):
    """Sampled episodes (temperature 1.0, 4 turns, 128 new tokens per turn) on the first val tasks."""
    from duckgym.agents.mlx_agent import AgentConfig, LocalAgent
    from duckgym.env import DuckEnv
    from duckgym.eval.run_eval import select_tasks
    from duckgym.sandbox import Profile
    from duckgym.tasks.report import load_taskset
    from duckgym.tasks.spec import TaskSet
    from duckgym.train.rollout import play_rollout

    tasks, _ = select_tasks(list(load_taskset()), "val", 3, seed=0)
    cfg = AgentConfig(max_turns=4, max_new_tokens=128, context_cap=CAP, temperature=1.0)
    agent = LocalAgent(policy, policy.tokenizer, cfg)
    out = []
    with DuckEnv(TaskSet(tasks), Profile.SEALED, "G0_loose", max_turns=cfg.max_turns) as env:
        for i, task in enumerate(tasks):
            for seed in (10 * i + 1, 10 * i + 2):
                out.append(play_rollout(agent, env, task.task_id, seed))
    return out


def test_replay_log_probs_match_sampling_log_probs_on_multi_turn_episodes(policy, rollouts, capsys):
    from duckgym.train import grpo

    model = grpo.LmReplay(policy.model)
    worst, turns, n_tokens = 0.0, [], 0
    for ro in rollouts:
        assert len(ro.tokens) == len(ro.action_mask) <= CAP
        assert ro.sample_logprobs is not None and len(ro.sample_logprobs) == sum(ro.action_mask) > 0
        replay = grpo.action_logprobs(model, *grpo.replay_arrays(ro.tokens, ro.action_mask)).tolist()
        diffs = [abs(a - b) for a, b in zip(replay, ro.sample_logprobs, strict=True)]
        assert max(diffs) < 0.05, (ro.task_id, ro.seed, max(diffs))
        worst = max(worst, max(diffs))
        turns.append(len(ro.turn_spans))
        n_tokens += len(diffs)
    assert sum(1 for t in turns if t >= 2) >= 4, turns  # the claim is about multi-turn episodes
    with capsys.disabled():
        print(f"\nreplay vs sampling: {len(rollouts)} episodes, turns {turns}, {n_tokens} action tokens, "
              f"largest |difference| {worst:.4f} per token (limit 0.05), "
              f"spliced turns {sum(r.spliced_turns for r in rollouts)}")


def test_head_at_action_positions_equals_the_models_own_forward_pass(policy, rollouts):
    """``LmReplay`` splits the model into hidden states and head: on a short prefix the picked
    log-probabilities must equal the log-softmax of the model's full logits."""
    import mlx.core as mx

    from duckgym.train import grpo

    ro = max(rollouts, key=lambda r: len(r.turn_spans))
    end = ro.turn_spans[0][1]
    tokens, mask = ro.tokens[:end], ro.action_mask[:end]
    inputs, targets, m = grpo.replay_arrays(tokens, mask)
    got = grpo.action_logprobs(grpo.LmReplay(policy.model), inputs, targets, m)
    logits = policy.model(mx.array(inputs)[None])[0].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    want = mx.array([logp[t, targets[t]].item() for t in range(len(targets)) if m[t]])
    assert got.shape == want.shape and mx.abs(got - want).max().item() < 1e-3


def test_chunked_head_gradient_equals_the_gradient_with_the_head_in_the_graph(policy, rollouts, capsys):
    """The trainer's path (frozen head applied a few positions at a time outside the graph) against
    the plain path (head inside the graph) on a real two-turn context. The model computes in float16,
    so the two agree to rounding, not exactly."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from duckgym.train import grpo
    from duckgym.train.rollout import Rollout

    class HeadInGraph(grpo.LmReplay):
        def head_is_frozen(self) -> bool:
            return False

    ro = max(rollouts, key=lambda r: len(r.turn_spans))
    end = ro.turn_spans[1][1]
    episode = Rollout("two-turn", ro.tokens[:end], ro.action_mask[:end], 1.0, {}, None)
    assert grpo.LmReplay(policy.model).head_is_frozen()
    loss_a, grads_a, _ = grpo.accumulate_gradients(grpo.LmReplay(policy.model), [episode], [1.0], head_chunk=16)
    loss_b, grads_b, _ = grpo.accumulate_gradients(HeadInGraph(policy.model), [episode], [1.0])
    a, b = dict(tree_flatten(grads_a)), dict(tree_flatten(grads_b))
    assert a.keys() == b.keys() and loss_a == pytest.approx(loss_b, abs=1e-4)
    assert a and all("lora" in k for k in a)  # only the adapters receive a gradient
    assert sum(v.size for v in a.values()) == policy.trainable
    assert loss_a > 0  # advantage 1: the loss is minus a mean log-probability
    diff = mx.sqrt(sum(((a[k] - b[k]).astype(mx.float32) ** 2).sum() for k in a)).item()
    norm = mx.sqrt(sum((b[k].astype(mx.float32) ** 2).sum() for k in b)).item()
    with capsys.disabled():
        print(f"\nchunked head vs head in graph: {end} tokens, {sum(episode.action_mask)} action tokens, "
              f"gradient norm {norm:.4f}, norm of the difference {diff:.6f} (relative {diff / norm:.5f})")
    assert norm > 0 and diff / norm < 0.02


def test_one_backward_at_the_context_cap_stays_under_the_ram_budget(capsys):
    """The largest episode the local trainer allows: 1,280 tokens of context, of which 4 turns of 128
    tokens are actions. ``scripts/bench_backward.py`` runs it in a fresh process (model load, LoRA, MLX
    cache capped at zero, one backward) and reports that process's peak physical footprint, which is
    larger than MLX's own peak counter and than the resident set size."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "bench_backward.py"
    run = subprocess.run([sys.executable, str(script), "--model", MODEL, "--tokens", str(CAP), "--turns", "4",
                          "--actions-per-turn", "128"], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    r = json.loads(run.stdout.strip().splitlines()[-1])
    assert r["tokens"] == CAP and r["action_tokens"] == 512 and r["backward_passes"] == 1 and r["head_frozen"]
    peak = max(r["peak_footprint_bytes"], r["mlx_peak_bytes"], r["max_rss_bytes"])
    with capsys.disabled():
        print(f"\none backward at {CAP} tokens ({r['action_tokens']} action tokens, {r['trainable_parameters']} "
              f"trainable parameters), fresh process: peak RAM {peak / 1e9:.2f} GB (peak footprint "
              f"{r['peak_footprint_bytes'] / 1e9:.2f} GB, of which {r['footprint_after_load_bytes'] / 1e9:.2f} GB "
              f"after loading; MLX peak {r['mlx_peak_bytes'] / 1e9:.2f} GB, max RSS {r['max_rss_bytes'] / 1e9:.2f} "
              f"GB; limit {RAM_LIMIT / 1e9:.2f} GB), {r['seconds_per_backward']:.1f} s (PROVISIONAL, shared machine)")
    assert peak < RAM_LIMIT
