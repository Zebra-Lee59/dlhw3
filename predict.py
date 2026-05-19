"""
唐诗自动写诗 - 推理脚本
功能：加载训练好的 checkpoint，根据用户给定的首句续写诗歌并打印结果
"""
import argparse
from pathlib import Path

import torch

from config import Config
from generate_utils import generate_poetry
from model import PoetryGRU


def main():
  """主函数：加载模型权重与词表，调用 generate_poetry 完成续写"""
  parser = argparse.ArgumentParser(description="Generate Tang poetry from a prefix")
  parser.add_argument("--prefix", type=str, default="湖光秋月两相和", help="续写起始诗句")
  parser.add_argument("--checkpoint", type=str, default="outputs/poetry_best.pth")
  parser.add_argument("--gpu", type=int, default=0, help="进程内 CUDA 编号（配合 CUDA_VISIBLE_DEVICES 使用）")
  parser.add_argument("--topk", type=int, default=8, help="top-k 采样；设为 1 即贪心解码")
  parser.add_argument("--temperature", type=float, default=0.8)
  args = parser.parse_args()

  cfg = Config()
  device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
  ckpt_path = Path(__file__).resolve().parent / args.checkpoint
  # 先加载到 CPU，避免 checkpoint 中保存的设备号与当前环境不一致
  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

  ix2word = ckpt["ix2word"]
  word2ix = ckpt["word2ix"]

  model = PoetryGRU(
    vocab_size=len(word2ix),
    embedding_dim=cfg.embedding_dim,
    hidden_dim=cfg.hidden_dim,
    pad_idx=cfg.pad_idx,
    gru_layers=cfg.gru_layers,
    dropout=cfg.dropout,
  ).to(device)
  model.load_state_dict(ckpt["model"])

  poem = generate_poetry(
    model,
    args.prefix,
    ix2word,
    word2ix,
    device,
    cfg.max_gen_len,
    args.topk,
    args.temperature,
  )
  print(poem)


if __name__ == "__main__":
  main()
