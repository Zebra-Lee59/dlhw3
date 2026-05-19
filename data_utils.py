"""
唐诗数据集加载与预处理
功能：读取 tang.npz，构造 <START>+诗句+<EOP> 训练序列，并构建 DataLoader
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_vocab(npz_path: Path):
  """
  加载预处理后的唐诗 npz 文件。
  Returns:
    raw: 原始诗词矩阵，形状 [N, 125]，居中 </s> 填充
    ix2word: 索引到汉字的字典
    word2ix: 汉字到索引的字典
  """
  data_npz = np.load(npz_path, allow_pickle=True)
  raw = data_npz["data"]
  ix2word = data_npz["ix2word"].item()
  word2ix = data_npz["word2ix"].item()
  return raw, ix2word, word2ix


def build_training_sequences(raw_data: np.ndarray, word2ix: dict, max_len: int = 125) -> torch.Tensor:
  """
  将居中填充的诗词转为统一训练格式：<START> + 正文 + <EOP> + </s> 补齐。
  与生成阶段以 <START> 开头、以 <EOP> 结束的逻辑保持一致。
  """
  start_id = word2ix["<START>"]
  eop_id = word2ix["<EOP>"]
  pad_id = word2ix["</s>"]

  sequences = []
  for row in raw_data:
    # 去掉首尾 </s>，只保留诗句正文
    content = row[row != pad_id].tolist()
    seq = [start_id] + content + [eop_id]
    if len(seq) > max_len:
      seq = seq[:max_len]
    else:
      seq.extend([pad_id] * (max_len - len(seq)))
    sequences.append(seq)

  return torch.tensor(sequences, dtype=torch.long)


def build_dataloader(data: torch.Tensor, batch_size: int, num_workers: int):
  """
  构造下一字预测用的 DataLoader。
  输入为序列前 T-1 个 token，标签为后 T-1 个 token（错位一位）。
  """
  inputs = data[:, :-1]
  targets = data[:, 1:]
  dataset = TensorDataset(inputs, targets)
  return DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    drop_last=True,
  )
