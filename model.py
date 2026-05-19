"""
唐诗字符级语言模型 - 网络结构定义
功能：定义 PoetryGRU（双层 GRU + LayerNorm + Dropout），用于下一字预测
说明：与实验指导书的「Embedding + 单层 LSTM + Linear」不同
"""
import torch
import torch.nn as nn


class PoetryGRU(nn.Module):
  """
  字符级诗歌生成模型：Embedding → 双层 GRU → LayerNorm → Dropout → Linear。
  支持训练时整句前向传播，以及推理时逐步传入单字并复用隐状态。
  """

  def __init__(
    self,
    vocab_size: int,
    embedding_dim: int,
    hidden_dim: int,
    pad_idx: int,
    gru_layers: int = 2,
    dropout: float = 0.4,
  ):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.gru_layers = gru_layers

    # 字嵌入；padding_idx 对应 </s>，不参与梯度更新
    self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
    self.embed_drop = nn.Dropout(dropout)
    # 双层 GRU 捕获长程依赖；batch_first=True 便于 [B, T] 输入
    self.gru = nn.GRU(
      embedding_dim,
      hidden_dim,
      num_layers=gru_layers,
      batch_first=True,
      dropout=dropout if gru_layers > 1 else 0.0,
    )
    self.norm = nn.LayerNorm(hidden_dim)
    self.out_drop = nn.Dropout(dropout)
    # 输出每个时间步在词表上的 logits
    self.fc = nn.Linear(hidden_dim, vocab_size)

  def forward(self, inputs: torch.Tensor, hidden=None):
    """
    前向传播。
    Args:
      inputs: [batch, seq_len] 字符索引序列
      hidden: GRU 初始隐状态，推理时可传入上一步状态
    Returns:
      logits: [batch * seq_len, vocab_size]
      hidden: 更新后的 GRU 隐状态
    """
    batch_size, seq_len = inputs.size()
    embeds = self.embed_drop(self.embedding(inputs))
    gru_out, hidden = self.gru(embeds, hidden)
    gru_out = self.out_drop(self.norm(gru_out))
    logits = self.fc(gru_out)
    logits = logits.reshape(batch_size * seq_len, -1)
    return logits, hidden
