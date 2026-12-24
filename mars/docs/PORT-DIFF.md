# PORT-DIFF — 相对上游/厂商 wheel 的移植差异

> 人可读的移植差异清单（构建/接口/行为三档）。完整勘察结论见根 `AGENTS.md`
> 「厂商 wheel 勘察结论」与「适配清单」。

## 相对上游 fla v0.5.0

| 档 | 差异 | 位置 |
|---|---|---|
| 构建 | 版本戳 `0.5.0+mars3.10.2.6torch2.13`；wheel 平台标签 cp312-cp312-linux_x86_64 | setup.py |
| 接口 | `fi_chunk_gated_delta_rule`（flashinfer 风格 varlen GDN，上游无此函数）；`fla/debug_log.py`（HC_FLASH_LINEAR_LOG 门控调用日志）；`fla/ops/kda/chunk_inter.py`（厂商孤儿文件，面一致保留） | fla/ops/gated_delta_rule/chunk.py 等 |
| 行为 | `fi_chunk_gated_delta_rule` 返回 bug 修复（output_final_state=False 时 return o 而非 None）；FLALayer 补 `get_max_length()`（transformers 5.x ABC）；cu_seqlens/chunk_indices int32→int64 强制转换（平台索引要求） | 见 AGENTS.md 适配清单 4/7 |
| 配置 | 32-warp autotune 配置批量移除（18 文件）+ STATIC_WARPS=16（2 文件，转支持）；private memory 安全配置空间（activations/layernorm）；chunk_bwd_kernel_dqkwg bf16 归约 fp32 提升 | 见 AGENTS.md 适配清单 3/5/6/11 |
| 删除 | CI/开发设施（.github/、pre-commit、flake8、benchmarks/、evals/、examples/、legacy/、scripts/、utils/、CONTRIBUTING 等） | — |

## 相对厂商预编 wheel

| 档 | 差异 | 说明 |
|---|---|---|
| 模块面 | 无差异（372 .py 逐文件对齐） | 含厂商新增文件 |
| native | 本树无 `fla_hpcc` native 扩展（45.8MB .so，4 个 GDN chunk kernel，无源码随附） | 3 处 import 改可选导入 + `_FLA_HPCC_AVAILABLE` 旗标；全部门控路径落等价 Triton（功能等价已验证，性能面降级） |
| 行为超集 | GDN chunk bf16 反向本树可运行（fp32 归约提升适配）；厂商 wheel 同 SDK 上该路径编译失败 | 本树为功能超集（12-19 取证） |
