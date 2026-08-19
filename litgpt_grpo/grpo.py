# Copyright (c) 2026
#
# GRPO 主训练循环，串联本项目的四个核心模块：
#   data.py      —— 加载 prompt + ground_truth
#   rollout.py   —— 用当前策略模型采样 group_size 份 response
#   reward.py    —— 规则打分
#   advantage.py —— 组内相对优势归一化
#   loss.py      —— clipped policy gradient + KL 惩罚
#
# 结构上模仿 litgpt/finetune/full.py 的 setup() -> main() -> fit() 三段式：
#   setup(): 解析参数、构建 Fabric、launch 分布式进程
#   main():  加载模型/tokenizer/optimizer/reference 模型，调用 fit()
#   fit():   真正的训练循环，每一步 = rollout -> reward -> advantage -> loss -> backward
#
# 与 SFT 最大的不同：GRPO 每个 step 需要两次前向传播——
#   1) 用当前策略模型做 rollout（无梯度，用 KV cache 加速）
#   2) 用当前策略模型对采样出的完整序列重新做一次 teacher-forcing 前向（有梯度，算 loss）
# 以及一次 reference 模型前向（无梯度，算 KL）。
# 这也是本项目想暴露给读者看的、GRPO 相比普通 SFT 训练循环"多出来的部分"。

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import lightning as L
import torch
from lightning.fabric.strategies import FSDPStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader

from litgpt.model import GPT, Block, Config
from litgpt.tokenizer import Tokenizer
from litgpt.types import LoggerChoice
from litgpt.utils import (
    check_valid_checkpoint_dir,
    choose_logger,
    get_default_supported_precision,
    init_out_dir,
    instantiate_torch_optimizer,
    load_checkpoint,
    num_parameters,
    parse_devices,
)

from litgpt_grpo.advantage import GroupAdvantageConfig, compute_group_relative_advantage
from litgpt_grpo.data import GRPOPromptDataset, grpo_collate_fn, load_examples
from litgpt_grpo.loss import GRPOLossConfig, compute_log_probs, grpo_loss
from litgpt_grpo.reward import RuleReward
from litgpt_grpo.rollout import (
    RolloutConfig,
    generate_batch,
    repeat_for_group,
    repeat_list_for_group,
    score_responses,
)


@dataclasses.dataclass
class GRPOTrainArgs:
    """训练相关超参，对应大纲.md 里 configs/gsm8k_qwen3_0.6b.yaml 的 train 字段。"""

    micro_batch_size: int = 8
    """每个 step 采样的 prompt 数量（未乘 group_size）。"""

    learning_rate: float = 1e-6
    """GRPO 阶段学习率通常远小于 SFT，因为是在已经收敛的 SFT checkpoint 基础上做微调。"""

    max_steps: int = 200
    """训练步数上限。"""

    save_interval: int = 50
    """每隔多少 step 保存一次 checkpoint。"""

    log_interval: int = 1


def setup(
    checkpoint_dir: Path,
    data_path: Path,
    out_dir: Path = Path("out/grpo"),
    precision: str | None = None,
    devices: int | str = 1,
    train: GRPOTrainArgs = GRPOTrainArgs(),
    rollout: RolloutConfig = RolloutConfig(),
    advantage: GroupAdvantageConfig = GroupAdvantageConfig(),
    loss: GRPOLossConfig = GRPOLossConfig(),
    logger_name: LoggerChoice = "csv",
    wandb_project: str = "litgpt-grpo",
    seed: int = 1337,
) -> None:
    """GRPO 训练入口。

    Arguments:
        checkpoint_dir: 初始策略模型的 checkpoint 目录（大纲.md 决定：加载主线 SFT 冷启动权重）。
        data_path: 训练数据文件（.parquet 或 .jsonl，见 data.py 支持的 schema）。
        out_dir: checkpoint 和日志输出目录。
        precision: 训练精度，默认按硬件自动选择。
        devices: GPU 数量。
        train / rollout / advantage / loss: 见各自 dataclass 的字段说明。
        logger_name: "csv" 或 "wandb"。
        wandb_project: 独立的 wandb project 名（不与主线项目共用，见 大纲.md 决策记录）。
        seed: 随机种子。
    """
    devices = parse_devices(devices)
    out_dir = init_out_dir(out_dir)
    check_valid_checkpoint_dir(checkpoint_dir)
    config = Config.from_file(checkpoint_dir / "model_config.yaml")

    precision = precision or get_default_supported_precision(training=True)
    logger = choose_logger(
        logger_name,
        out_dir,
        name=f"grpo-{config.name}",
        log_args={"project": wandb_project} if logger_name == "wandb" else None,
    )

    # 0.6B 模型单卡 80G 完全放得下，用 DDP（数据并行）而非 FSDP（参数分片）。
    # FSDP 对 KV cache 自回归生成有严重性能问题：每次 token 解码时需要 all-gather
    # 重建完整参数（即便用 summon_full_params 包住也要在 context 内额外持有全量参数），
    # 导致 rollout 阶段极慢。DDP 下每卡持有完整参数副本，rollout 无通信开销，
    # 只在 backward 结束时做一次梯度 all-reduce，性能与单卡基本一致。
    strategy = "ddp" if devices > 1 else "auto"
    fabric = L.Fabric(devices=devices, strategy=strategy, precision=precision, loggers=logger)
    fabric.launch(
        main,
        devices,
        seed,
        config,
        checkpoint_dir,
        data_path,
        out_dir,
        train,
        rollout,
        advantage,
        loss,
    )


def main(
    fabric: L.Fabric,
    devices: int,
    seed: int,
    config: Config,
    checkpoint_dir: Path,
    data_path: Path,
    out_dir: Path,
    train: GRPOTrainArgs,
    rollout_cfg: RolloutConfig,
    advantage_cfg: GroupAdvantageConfig,
    loss_cfg: GRPOLossConfig,
) -> None:
    fabric.seed_everything(seed)

    tokenizer = Tokenizer(checkpoint_dir)
    examples = load_examples(data_path)
    dataset = GRPOPromptDataset(examples, tokenizer=tokenizer, max_prompt_length=512)
    dataloader = DataLoader(
        dataset,
        batch_size=train.micro_batch_size,
        shuffle=True,
        collate_fn=lambda samples: grpo_collate_fn(samples, pad_id=0),
    )
    dataloader = fabric.setup_dataloaders(dataloader)

    checkpoint_path = checkpoint_dir / "lit_model.pth"

    # 策略模型（会被更新）
    with fabric.init_module(empty_init=(fabric.world_size > 1)):
        policy_model = GPT(config)
    fabric.print(f"Number of trainable parameters: {num_parameters(policy_model, requires_grad=True):,}")
    load_checkpoint(fabric, policy_model, checkpoint_path)
    policy_model = fabric.setup(policy_model)

    # reference 模型（冻结，只用来算 KL，防止策略跑飞）
    # 用 deepcopy 从同一个 SFT checkpoint 初始化，训练全程不更新参数。
    #
    # 注意：这里故意不调用 fabric.setup_module(ref_model)！
    # 在 devices>1（DDP strategy）下，setup_module 会用 DistributedDataParallel 包装模型，
    # 而 DDP 假设每次 forward 之后都会有一次对应的 backward 来触发梯度 all-reduce 的
    # reducer/bucket 机制。ref_model 每个 step 都要 forward（算 KL 用），但因为在
    # torch.no_grad() 下、从不调用 backward()，DDP 内部的 reducer 状态永远得不到消费，
    # 实测会在训练循环第 2 个 step 卡死，最终被 NCCL watchdog 在 30 分钟后强杀
    # （ProcessGroupNCCL Watchdog caught collective operation timeout）。
    # 修复：ref_model 只用 fabric.to_device() 搬到正确设备 + fabric 精度上下文里创建，
    # 不经过策略包装，全程保持普通 nn.Module，天然没有梯度同步，也就没有这个问题。
    with fabric.init_module(empty_init=(fabric.world_size > 1)):
        ref_model = GPT(config)
    load_checkpoint(fabric, ref_model, checkpoint_path)
    ref_model = fabric.to_device(ref_model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = instantiate_torch_optimizer("AdamW", policy_model.parameters(), lr=train.learning_rate)
    optimizer = fabric.setup_optimizers(optimizer)

    reward_fn = RuleReward()

    state = {"model": policy_model, "optimizer": optimizer, "step_count": 0}

    train_time = time.perf_counter()
    fit(
        fabric=fabric,
        policy_model=policy_model,
        ref_model=ref_model,
        optimizer=optimizer,
        dataloader=dataloader,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        train=train,
        rollout_cfg=rollout_cfg,
        advantage_cfg=advantage_cfg,
        loss_cfg=loss_cfg,
        out_dir=out_dir,
        checkpoint_dir=checkpoint_dir,
        state=state,
    )
    fabric.print(f"Training time: {time.perf_counter() - train_time:.2f}s")

    save_path = out_dir / "final" / "lit_model.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fabric.save(save_path, {"model": state["model"]})


def fit(
    fabric: L.Fabric,
    policy_model: GPT,
    ref_model: GPT,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    tokenizer: Tokenizer,
    reward_fn: RuleReward,
    train: GRPOTrainArgs,
    rollout_cfg: RolloutConfig,
    advantage_cfg: GroupAdvantageConfig,
    loss_cfg: GRPOLossConfig,
    out_dir: Path,
    checkpoint_dir: Path,
    state: dict,
) -> None:
    train_iterator = iter(dataloader)

    while state["step_count"] < train.max_steps:
        step_t0 = time.perf_counter()
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(dataloader)
            batch = next(train_iterator)

        metrics = grpo_step(
            fabric=fabric,
            policy_model=policy_model,
            ref_model=ref_model,
            optimizer=optimizer,
            batch=batch,
            tokenizer=tokenizer,
            reward_fn=reward_fn,
            rollout_cfg=rollout_cfg,
            advantage_cfg=advantage_cfg,
            loss_cfg=loss_cfg,
        )
        state["step_count"] += 1

        if state["step_count"] % train.log_interval == 0:
            metrics["step"] = state["step_count"]
            metrics["step_time"] = time.perf_counter() - step_t0
            fabric.print(
                f"step {state['step_count']} | "
                f"reward: {metrics['reward/mean']:.4f} | "
                f"loss: {metrics['loss/total']:.4f} | "
                f"kl: {metrics['loss/kl']:.6f} | "
                f"resp_len: {metrics['response/mean_length']:.1f} | "
                f"{metrics['step_time']:.2f}s/step"
            )
            fabric.log_dict(metrics, step=state["step_count"])

        if train.save_interval and state["step_count"] % train.save_interval == 0:
            checkpoint_file = out_dir / f"step-{state['step_count']:06d}" / "lit_model.pth"
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            fabric.save(checkpoint_file, state)


def grpo_step(
    fabric: L.Fabric,
    policy_model: GPT,
    ref_model: GPT,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    tokenizer: Tokenizer,
    reward_fn: RuleReward,
    rollout_cfg: RolloutConfig,
    advantage_cfg: GroupAdvantageConfig,
    loss_cfg: GRPOLossConfig,
) -> dict[str, torch.Tensor | float]:
    """单个 GRPO 训练 step，是本项目最核心的一段代码，完整走一遍
    rollout -> reward -> advantage -> loss -> backward 的流程。"""
    prompt_ids = batch["prompt_ids"]  # (micro_batch, prompt_len)，左 padding
    ground_truths = batch["ground_truths"]
    group_size = rollout_cfg.group_size

    # ---- 1. Rollout：每条 prompt 重复采样 group_size 份 ----
    grouped_prompt_ids = repeat_for_group(prompt_ids, group_size)  # (micro_batch * group_size, prompt_len)
    grouped_ground_truths = repeat_list_for_group(ground_truths, group_size)

    # 关键：必须显式传入 max_seq_length，否则 set_kv_cache 会退回用
    # GPT.__init__ 里 `self.max_seq_length = self.config.block_size` 的默认值
    # （Qwen3 系列高达 40960）来分配 KV cache / mask_cache，batch 稍大就直接 OOM——
    # 这正是本项目 v1 阶段实测出的真实 bug（配合大纲.md 的记录）。
    rollout_seq_length = grouped_prompt_ids.size(1) + rollout_cfg.max_new_tokens
    # DDP 模式下每卡持有完整参数，rollout 时无跨卡通信开销。
    # generate_batch 自带 @torch.no_grad() 阻断梯度，fabric.init_tensor() 用于分配 KV cache tensor。
    with fabric.init_tensor():
        policy_model.set_kv_cache(batch_size=grouped_prompt_ids.size(0), max_seq_length=rollout_seq_length)
    response_ids, response_mask, old_log_probs_rollout = generate_batch(
        policy_model, grouped_prompt_ids, rollout_cfg, eos_id=tokenizer.eos_id, pad_id=0
    )
    policy_model.clear_kv_cache()

    response_texts = decode_responses(tokenizer, response_ids, response_mask)

    # ---- 2. Reward：规则打分 ----
    rewards = score_responses(response_texts, grouped_ground_truths, reward_fn=reward_fn).to(fabric.device)

    # ---- 3. Advantage：组内相对优势归一化 ----
    advantages = compute_group_relative_advantage(rewards, group_size=group_size, config=advantage_cfg)

    # ---- 4. 重新前向计算 log_probs（有梯度）+ reference log_probs（无梯度，算 KL）----
    full_ids = torch.cat([grouped_prompt_ids, response_ids], dim=-1)
    prompt_len = grouped_prompt_ids.size(1)

    logits = policy_model(full_ids)
    # 显存优化：log_softmax 的输入只保留 response 部分对应的 logits，
    # 即 logits[:, prompt_len-1:-1, :] 预测的是 response 的每一个 token。
    # 避免对完整的 (batch, full_len, vocab) 做 log_softmax 产生的中间 tensor OOM。
    # compute_log_probs 约定 logits[:, t, :] 预测 tokens[:, t+1]，
    # 所以 response token 的 log_probs 对应 logits[:, prompt_len-1:, :] 预测 full_ids[:, prompt_len:]
    response_logits = logits[:, prompt_len - 1 :, :]  # (batch, response_len, vocab)
    log_probs = compute_log_probs(response_logits, full_ids[:, prompt_len - 1 :])  # (batch, response_len)
    del logits  # 立刻释放完整 logits，避免和 ref_logits 同时在显存里

    with torch.no_grad():
        ref_logits = ref_model(full_ids)
        ref_response_logits = ref_logits[:, prompt_len - 1 :, :]
        ref_log_probs = compute_log_probs(ref_response_logits, full_ids[:, prompt_len - 1 :])

    # ---- 5. GRPO Loss：clipped policy gradient + KL 惩罚 ----
    total_loss, loss_metrics = grpo_loss(
        log_probs=log_probs,
        old_log_probs=old_log_probs_rollout,
        ref_log_probs=ref_log_probs,
        advantages=advantages,
        response_mask=response_mask,
        config=loss_cfg,
    )

    optimizer.zero_grad()
    fabric.backward(total_loss)
    optimizer.step()

    response_lengths = response_mask.sum(dim=-1).float()
    metrics = {
        **loss_metrics,
        "reward/mean": rewards.mean().item(),
        "reward/std": rewards.std().item(),
        "response/mean_length": response_lengths.mean().item(),
    }
    return metrics


def decode_responses(
    tokenizer: Tokenizer,
    response_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> list[str]:
    """把一个 batch 的 response token id 解码成文本，只保留 mask=1 的真实 token（丢弃 padding）。

    每一行单独过滤+解码（而不是整个 batch 一起 decode），是因为不同样本的真实长度不同，
    必须先用 response_mask 去掉 padding 再交给 tokenizer，否则 pad_id 对应的字符会混入文本，
    干扰 reward.py 的 <answer> 标签解析。
    """
    texts = []
    for row_ids, row_mask in zip(response_ids, response_mask):
        valid_ids = row_ids[row_mask.bool()]
        texts.append(tokenizer.decode(valid_ids))
    return texts


def _cli_main() -> None:
    """命令行入口：`python -m litgpt_grpo.grpo --config configs/xxx.yaml`。

    用 jsonargparse.CLI 把 setup() 的参数（含嵌套 dataclass：GRPOTrainArgs /
    RolloutConfig / GroupAdvantageConfig / GRPOLossConfig）自动映射为 CLI 参数，
    与 litgpt 官方脚本（见 litgpt/__main__.py）的写法保持一致。
    """
    import torch
    from jsonargparse import CLI

    torch.set_float32_matmul_precision("high")
    CLI(setup)


if __name__ == "__main__":
    _cli_main()
