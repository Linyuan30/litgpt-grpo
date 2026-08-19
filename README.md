# litgpt-grpo

A from-scratch, single-file GRPO implementation built on top of [litgpt](https://github.com/Lightning-AI/litgpt). No `trl`, no `verl`, no `OpenRLHF` — just litgpt + PyTorch. The entire training loop lives in one [~400-line file](litgpt_grpo/grpo.py), so anyone can read it end-to-end and understand exactly what GRPO does.

## Why?

Existing GRPO implementations live inside heavy RL frameworks (`trl`, `verl`, `OpenRLHF`) with layers of abstraction — Ray scheduling, FSDP sharding, vLLM rollout separation. That's great for production, but terrible for understanding **what GRPO actually does at the algorithm level**. This project strips it down to the bare essentials.

| | Framework-based GRPO | **litgpt-grpo** |
|---|---|---|
| Dependencies | Ray + vLLM + FSDP + veRL/trl | litgpt + PyTorch + Lightning |
| Core training loop | Spread across thousands of lines | **One file, ~400 lines** |
| What you read | Config files + framework docs | The actual algorithm |

## GRPO vs PPO in 5 lines of code

PPO needs a **Critic model** to estimate the value baseline `V(s)`, then computes advantage as `A = r - V(s)`. The Critic takes a full model's worth of VRAM, needs separate training, and can destabilize the whole system if its estimates are off.

GRPO's insight: instead of training a model to guess "is this response above average?", just **sample a group and compute the statistics directly**:

```python
# advantage.py — the entire "advantage estimation" of GRPO, in 3 lines:
group_mean = grouped.mean(dim=1, keepdim=True)        # ← replaces the Critic's V(s)
group_std  = grouped.std(dim=1, keepdim=True)
advantages = (grouped - group_mean) / (group_std + eps) # ← normalized per-prompt
```

That's it. One `std` call replaces an entire Critic model. This is why GRPO uses less VRAM and is simpler to implement than PPO.

## How it works

Each training step is a 5-stage pipeline, all visible in [`grpo.py`](litgpt_grpo/grpo.py):

```
┌─────────┐    ┌─────────┐    ┌─────────────┐    ┌──────────┐    ┌─────────┐
│ Rollout │───►│ Reward  │───►│ Advantage   │───►│   Loss    │───►│ Backward│
│ (sample │    │ (rule-  │    │ (group-     │    │ (clipped  │    │ (grad   │
│  G resp)│    │  based) │    │  normalize) │    │  PG + KL) │    │  update)│
└─────────┘    └─────────┘    └─────────────┘    └──────────┘    └─────────┘
```

1. **Rollout** ([`rollout.py`](litgpt_grpo/rollout.py)) — Sample `group_size` responses per prompt using KV-cache-accelerated autoregressive generation
2. **Reward** ([`reward.py`](litgpt_grpo/reward.py)) — Rule-based: regex-extract `<answer>`, normalize, compare to ground truth. No reward model trained.
3. **Advantage** ([`advantage.py`](litgpt_grpo/advantage.py)) — Group-relative normalization: `A_i = (r_i - mean) / (std + eps)`
4. **Loss** ([`loss.py`](litgpt_grpo/loss.py)) — Clipped policy gradient + KL penalty to a frozen reference model
5. **Backward** ([`grpo.py`](litgpt_grpo/grpo.py)) — Standard gradient update via Lightning Fabric

## Quick Start

```bash
# Install
pip install -e ".[train]"

# Prepare data (links GSM8K parquet from the main project)
bash scripts/prepare_data.sh ../train

# Convert HF checkpoint to litgpt format
cp -r ../model/Qwen3-0.6B-Base checkpoints/Qwen3-0.6B-Base
python -c "from pathlib import Path; from litgpt.scripts.convert_hf_checkpoint import convert_hf_checkpoint; \
  convert_hf_checkpoint(Path('checkpoints/Qwen3-0.6B-Base'), dtype='bfloat16')"

# Smoke test (5 steps, ~2 min on single GPU)
python -m litgpt_grpo.grpo --config configs/smoke_test.yaml

# Full training (single GPU)
bash scripts/run_grpo.sh configs/gsm8k_qwen3_0.6b.yaml

# 8-GPU DDP training
bash scripts/run_grpo.sh configs/gsm8k_qwen3_0.6b_8gpu.yaml
```

## Configuration

All hyperparameters are in YAML configs, structured to mirror the code's dataclasses:

| Config | Purpose | GPUs | Steps |
|---|---|---|---|
| `smoke_test.yaml` | Verify the pipeline runs (Base model) | 1 | 5 |
| `smoke_test_sft.yaml` | Verify with SFT checkpoint (real reward signal) | 1 | 5 |
| `gsm8k_qwen3_0.6b.yaml` | Default single-GPU training | 1 | 400 |
| `gsm8k_qwen3_0.6b_8gpu.yaml` | 8×A100 scaled training | 8 | 2000 |

## Project Structure

```
litgpt-grpo/
├── litgpt_grpo/
│   ├── grpo.py          # Core training loop: setup() → main() → fit() → grpo_step()
│   ├── rollout.py       # KV-cache batch generation + log-prob recording
│   ├── advantage.py     # Group-relative advantage (the "GRPO in 3 lines" file)
│   ├── loss.py          # Clipped policy gradient + low-variance KL estimator
│   ├── reward.py        # Rule-based reward: answer extraction + normalization
│   └── data.py          # Parquet/JSONL loader, ChatML prompt rendering
├── configs/             # YAML configs (smoke test → full 8-GPU training)
├── scripts/             # Data prep, training launch, checkpoint conversion + eval
├── tests/               # Unit tests (advantage normalization, reward scoring, loss)
├── .github/workflows/   # CI: CPU-only pytest on Python 3.10/3.11/3.12
└── pyproject.toml       # Dependencies: torch (core), litgpt+lightning (train extra)
```

## Testing

Unit tests cover the algorithmic core (no GPU needed):

```bash
pip install -e ".[test]"
pytest -v tests/
```

CI runs automatically on push via [GitHub Actions](.github/workflows/cpu-tests.yml).

## Design Decisions

- **DDP over FSDP**: For 0.6B models, FSDP's per-token all-gather during KV-cache generation is a severe performance bottleneck. DDP holds full parameters per card — rollout has zero communication overhead, and gradient sync happens once per step.
- **No DDP wrapper on reference model**: The frozen reference model (for KL computation) is never wrapped in `DistributedDataParallel`. DDP assumes every `forward` has a matching `backward`; the ref model only does forward under `torch.no_grad()`, which causes NCCL watchdog timeouts on step 2+. See the comment in [`grpo.py`](litgpt_grpo/grpo.py) for the full debugging story.
- **Fused cross-entropy for log-probs**: Instead of `F.log_softmax(logits)` (which materializes a full `(batch, seq_len, 152064)` tensor for Qwen3's vocab), we use `F.cross_entropy(reduction="none")` — the fused kernel computes log-softmax and gathers the target in one pass, cutting peak VRAM by ~`seq_len`×.

## Acknowledgements

- [litgpt](https://github.com/Lightning-AI/litgpt) — the "no abstraction" LLM toolkit this project is built on
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — original GRPO paper
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — RL training paradigm that inspired this project
- [Qwen3](https://huggingface.co/Qwen) — base model

## License

MIT
