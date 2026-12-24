# mars/samples — Demo 案例总述

| 案例 | 说明 | 运行 |
|---|---|---|
| [gdn-demo/](gdn-demo/) | GDN chunk 算子前向 + GatedDeltaNet 模型 forward/generate（bf16，native 触发 shape 走 Triton 回退） | `CUDA_VISIBLE_DEVICES=1 python mars/samples/gdn-demo/gdn_demo.py` |

每个案例文件夹自带 README（运行说明 + 预期输出 + 最近一次真机结果记录）。