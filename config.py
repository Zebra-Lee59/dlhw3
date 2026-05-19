"""
唐诗自动写诗实验 - 全局超参数配置
功能：集中管理数据路径、词表特殊符号、模型结构、训练与生成相关超参数
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
  """实验默认配置，可通过 train.py 命令行参数覆盖部分训练项"""

  # 数据与输出路径
  data_path: Path = Path(__file__).resolve().parent / "tang.npz"
  output_dir: Path = Path(__file__).resolve().parent / "outputs"

  # 词表规模与特殊 token（与 tang.npz 中一致）
  vocab_size: int = 8293
  pad_idx: int = 8292
  start_token: str = "<START>"
  eop_token: str = "<EOP>"
  pad_token: str = "</s>"

  # 模型结构（双层 GRU，与指导书单层 LSTM 不同）
  embedding_dim: int = 128
  hidden_dim: int = 256
  gru_layers: int = 2
  dropout: float = 0.4

  # 训练超参数
  batch_size: int = 128
  num_workers: int = 4
  epochs: int = 15
  lr: float = 1e-3
  weight_decay: float = 1e-5
  grad_clip: float = 5.0

  # 生成超参数
  max_gen_len: int = 125
  sample_topk: int = 1          # 1 表示贪心解码；>1 时从 top-k 中随机采样
  temperature: float = 1.0

  # 日志与 checkpoint 间隔
  log_every: int = 100
  save_every: int = 5
