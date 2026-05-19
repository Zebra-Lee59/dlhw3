"""
唐诗自动写诗 - 训练脚本
功能：加载 tang.npz，训练 PoetryGRU，保存最佳模型，并定期打印续写示例
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from data_utils import build_dataloader, build_training_sequences, load_vocab
from generate_utils import generate_poetry
from model import PoetryGRU


def get_device(gpu_id: int | None):
  """根据 GPU 编号返回 torch.device；无 GPU 时回退到 CPU"""
  if gpu_id is not None and torch.cuda.is_available():
    return torch.device(f"cuda:{gpu_id}")
  if torch.cuda.is_available():
    return torch.device("cuda")
  return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip):
  """训练单个 epoch：前向、计算损失、反向传播、梯度裁剪，返回平均 batch 损失"""
  model.train()
  total_loss = 0.0
  total_batches = 0

  for inputs, targets in loader:
    inputs = inputs.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(inputs)
    loss = criterion(logits, targets.reshape(-1))
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    total_loss += loss.item()
    total_batches += 1

  return total_loss / max(total_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
  """在验证集上评估平均交叉熵损失（eval 模式，不更新参数）"""
  model.eval()
  total_loss = 0.0
  total_batches = 0

  for inputs, targets in loader:
    inputs = inputs.to(device, non_blocking=True)
    targets = targets.to(device, non_blocking=True)
    logits, _ = model(inputs)
    loss = criterion(logits, targets.reshape(-1))
    total_loss += loss.item()
    total_batches += 1

  return total_loss / max(total_batches, 1)


def main():
  """主函数：解析参数、构建数据与模型、训练循环、保存 checkpoint 与训练日志"""
  parser = argparse.ArgumentParser(description="Train Tang poetry generation model")
  parser.add_argument("--gpu", type=int, default=1, help="CUDA 设备编号（配合 CUDA_VISIBLE_DEVICES）")
  parser.add_argument("--epochs", type=int, default=None)
  parser.add_argument("--batch-size", type=int, default=None)
  parser.add_argument("--resume", type=str, default=None, help="从 checkpoint 继续训练")
  parser.add_argument("--demo-prefix", type=str, default="湖光秋月两相和")
  args = parser.parse_args()

  cfg = Config()
  if args.epochs is not None:
    cfg.epochs = args.epochs
  if args.batch_size is not None:
    cfg.batch_size = args.batch_size

  cfg.output_dir.mkdir(parents=True, exist_ok=True)
  device = get_device(args.gpu)
  print(f"Using device: {device}")

  # 数据准备：构造 START/EOP 序列，按 95%/5% 划分训练与验证集
  raw_data, ix2word, word2ix = load_vocab(cfg.data_path)
  data = build_training_sequences(raw_data, word2ix)
  n = data.size(0)
  split = int(n * 0.95)
  train_data = data[:split]
  val_data = data[split:]

  train_loader = build_dataloader(train_data, cfg.batch_size, cfg.num_workers)
  val_loader = build_dataloader(val_data, cfg.batch_size, cfg.num_workers)

  # 模型、损失函数与优化器
  model = PoetryGRU(
    vocab_size=len(word2ix),
    embedding_dim=cfg.embedding_dim,
    hidden_dim=cfg.hidden_dim,
    pad_idx=cfg.pad_idx,
    gru_layers=cfg.gru_layers,
    dropout=cfg.dropout,
  ).to(device)

  criterion = nn.CrossEntropyLoss(ignore_index=cfg.pad_idx, label_smoothing=0.05)
  optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
  scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

  # 可选：从断点恢复
  start_epoch = 1
  if args.resume:
    ckpt = torch.load(args.resume, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch = ckpt["epoch"] + 1
    print(f"Resumed from {args.resume} at epoch {start_epoch}")

  best_val = float("inf")
  history = []

  for epoch in range(start_epoch, cfg.epochs + 1):
    t0 = time.time()
    train_loss = train_one_epoch(
      model, train_loader, criterion, optimizer, device, cfg.grad_clip
    )
    val_loss = evaluate(model, val_loader, criterion, device)
    scheduler.step()

    elapsed = time.time() - t0
    record = {
      "epoch": epoch,
      "train_loss": train_loss,
      "val_loss": val_loss,
      "lr": scheduler.get_last_lr()[0],
      "seconds": elapsed,
    }
    history.append(record)
    print(
      f"Epoch {epoch:02d}/{cfg.epochs} | train {train_loss:.4f} | val {val_loss:.4f} | "
      f"lr {record['lr']:.2e} | {elapsed:.1f}s"
    )

    # 保存最新与最佳 checkpoint（含词表，便于 predict.py 直接加载）
    ckpt = {
      "epoch": epoch,
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "scheduler": scheduler.state_dict(),
      "config": cfg.__dict__,
      "ix2word": ix2word,
      "word2ix": word2ix,
    }
    torch.save(ckpt, cfg.output_dir / "poetry_last.pth")

    if val_loss < best_val:
      best_val = val_loss
      torch.save(ckpt, cfg.output_dir / "poetry_best.pth")
      print(f"  saved best checkpoint (val_loss={best_val:.4f})")

    # 每隔 save_every 个 epoch 打印一次续写示例
    if epoch % cfg.save_every == 0:
      demo = generate_poetry(
        model,
        args.demo_prefix,
        ix2word,
        word2ix,
        device,
        cfg.max_gen_len,
        cfg.sample_topk,
        cfg.temperature,
      )
      print(f"  demo: {args.demo_prefix} -> {demo}")

  # 写入训练曲线 JSON
  with open(cfg.output_dir / "train_history.json", "w", encoding="utf-8") as f:
    json.dump(history, f, ensure_ascii=False, indent=2)

  # 训练结束：用多个常见首句做最终演示
  print("\nFinal samples:")
  for prefix in [args.demo_prefix, "春眠不觉晓", "床前明月光"]:
    poem = generate_poetry(
      model,
      prefix,
      ix2word,
      word2ix,
      device,
      cfg.max_gen_len,
      cfg.sample_topk,
      cfg.temperature,
    )
    print(f"{prefix} -> {poem}")


if __name__ == "__main__":
  main()
