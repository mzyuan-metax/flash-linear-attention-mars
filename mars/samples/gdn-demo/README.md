# gdn-demo — GDN 算子 + GatedDeltaNet 模型生成案例

## 运行

```bash
# 真机（fla venv；GPU 编号以 ht-smi 空闲情况为准）
CUDA_VISIBLE_DEVICES=1 python mars/samples/gdn-demo/gdn_demo.py
```

前置：`HPCC_PATH=/opt/hpcc`（脚本自动 export，先于 import torch）；
transformers 栈在位（模型层需要）。

## 内容

1. **算子级**：`chunk_gated_delta_rule`（bf16，B2 T512 H4 HV4 D128——
   native 触发 shape，本树走等价 Triton 路径）前向，校验输出形状与有限性。
2. **模型级**：`GatedDeltaNetForCausalLM`（2 层小配置）forward +
   `generate`（8 token 增量解码，KV cache 路径），校验 logits 形状与有限性。

## 预期输出

```
[op] chunk_gated_delta_rule: o=(2, 512, 4, 128) ht=(2, 4, 128, 128) finite=True
[model] forward: logits=(1, 32, 256) finite=True
[model] generate: (1, 40) finite=True
[demo] ALL OK
```

最近一次真机运行结果记录：`results.txt`。