---
layout: post
title: "vLLM 入门与实践指南"
date: 2026-02-15 02:00:00 +0800
categories: [AI, LLM, 工程]
tags: [vllm, 推理优化, 部署]
---

## 什么是 vLLM

vLLM 是一个高性能的大语言模型推理和服务引擎，核心特性：
- **PagedAttention**：创新的注意力机制，大幅提升 GPU 利用率
- **连续批处理**：动态批处理请求，提高吞吐量
- **张量并行**：支持多 GPU 分布式推理

## 快速开始

### 1. 安装

```bash
# 基础安装
pip install vllm

# 最新版（推荐）
pip install vllm --upgrade
```

### 2. 启动服务

```bash
# 单机单卡
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-7b-hf \
  --port 8000

# 多卡并行（4张GPU）
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-2-70b-hf \
  --tensor-parallel-size 4 \
  --port 8000
```

### 3. API 调用

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"
)

response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-hf",
    messages=[{"role": "user", "content": "你好"}]
)
print(response.choices[0].message.content)
```

## 核心概念

### PagedAttention 原理

| 特性 | 传统方法 | vLLM PagedAttention |
|------|----------|---------------------|
| 内存管理 | 预分配连续块 | 动态分页分配 |
| 内存浪费 | 20%-40% | <5% |
| 批处理 | 静态 | 动态连续批处理 |

### 关键参数

```python
from vllm import LLM, SamplingParams

# 创建模型实例
llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=1,      # GPU数量
    gpu_memory_utilization=0.9,  # GPU内存使用比例
    max_num_seqs=256             # 最大并发序列数
)

# 采样参数
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.95,
    max_tokens=512
)
```

## 生产环境部署

### Docker 部署

```bash
docker run --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-2-7b-hf
```

### 性能优化

```bash
# 开启 FP16 量化
--dtype float16

# 使用 AWQ 量化模型
--quantization awq

# 开启前缀缓存（重复提示词加速）
--enable-prefix-caching

# 异步输出处理
--async-output-processing
```

## 监控与指标

```bash
# 查看服务端指标
curl http://localhost:8000/metrics

# 关键指标
- vllm:gpu_cache_usage_perc    # GPU缓存使用率
- vllm:num_requests_running    # 运行中请求数
- vllm:time_to_first_token_seconds  # 首token延迟
```

## 学习资源

1. **官方文档**: https://docs.vllm.ai/
2. **GitHub**: https://github.com/vllm-project/vllm
3. **论文**: [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

## 常见问题

**Q: OOM 错误怎么办？**
- 降低 `gpu_memory_utilization`
- 减少 `max_model_len`
- 使用量化模型（AWQ/GPTQ）

**Q: 支持哪些模型？**
- Llama、Mistral、Qwen、Baichuan、ChatGLM 等主流模型
- 查看: https://docs.vllm.ai/en/latest/models/supported_models.html

**Q: 与 TGI、TensorRT-LLM 对比？**
- vLLM：易用性好、社区活跃、PagedAttention 创新
- TGI：HuggingFace 官方、生态丰富
- TensorRT-LLM：NVIDIA 官方、极致性能

---

*最后更新: 2026-02-15*
