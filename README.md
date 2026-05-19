# 实验3：自动写诗

基于唐诗数据集 `tang.npz` 的字符级诗歌生成。网络结构与实验指导书示例不同，采用 **双层 GRU + LayerNorm + Dropout**（指导书为单层 LSTM）。

## 环境

```bash
conda activate unsloth
cd deeplearning_homework/zidongxieshi
```

## 训练（默认使用 GPU 1）

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --gpu 0
```

说明：`--gpu 0` 表示进程内可见的第一块卡；配合 `CUDA_VISIBLE_DEVICES=1` 即物理 GPU1。

## 生成

```bash
CUDA_VISIBLE_DEVICES=1 python predict.py --prefix "湖光秋月两相和"
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `config.py` | 超参数 |
| `model.py` | PoetryGRU 模型 |
| `data_utils.py` | 数据加载 |
| `generate_utils.py` | 续写与采样 |
| `train.py` | 训练脚本 |
| `predict.py` | 推理脚本 |
| `outputs/` | 模型与训练日志 |

## 模型结构（与指导书差异）

指导书：Embedding → 单层 LSTM → Linear。

本实验：Embedding → **双层 GRU** → **LayerNorm** → **Dropout** → Linear；训练序列格式为 `<START> + 诗句 + <EOP>`，生成时支持给定首句续写。
