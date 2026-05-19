"""
诗歌续写生成工具
功能：给定首句，从 <START> 开始逐字生成，支持 teacher forcing 前缀与 top-k 采样
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_poetry(
  model,
  start_words: str,
  ix2word: dict,
  word2ix: dict,
  device: torch.device,
  max_gen_len: int = 125,
  topk: int = 1,
  temperature: float = 1.0,
):
  """
  根据用户给定的首句续写整首诗。
  Args:
    model: 训练好的 PoetryGRU
    start_words: 用户指定的开头汉字，如「湖光秋月两相和」
    ix2word / word2ix: 词表映射
    max_gen_len: 最大生成步数
    topk: 1 为贪心；>1 时在概率最高的 k 个字中随机采样
    temperature: 采样温度，越大越随机
  Returns:
    拼接后的完整诗句字符串
  """
  model.eval()
  results = list(start_words)
  start_len = len(start_words)

  start_id = word2ix["<START>"]
  pad_id = word2ix["</s>"]
  # 生成过程中禁止再次输出 START 与 padding
  forbid_ids = {start_id, pad_id}

  input_token = torch.tensor([[start_id]], dtype=torch.long, device=device)
  hidden = None

  for step in range(max_gen_len):
    logits, hidden = model(input_token, hidden)
    logits = logits[-1] / max(temperature, 1e-5)
    for fid in forbid_ids:
      logits[fid] = -1e9

    if step < start_len:
      # 前缀阶段：强制使用用户给定的字，不采用模型预测
      next_word = results[step]
      next_id = word2ix[next_word]
    else:
      # 续写阶段：根据 logits 选择下一个字
      if topk > 1:
        values, indices = torch.topk(logits, min(topk, logits.numel()))
        probs = F.softmax(values, dim=-1)
        pick = torch.multinomial(probs, 1).item()
        next_id = indices[pick].item()
      else:
        next_id = torch.argmax(logits).item()
      next_word = ix2word[next_id]
      results.append(next_word)

    # 遇到结束符则停止生成
    if next_word == "<EOP>":
      if results and results[-1] == "<EOP>":
        results.pop()
      break

    input_token = torch.tensor([[next_id]], dtype=torch.long, device=device)

  return "".join(results)
