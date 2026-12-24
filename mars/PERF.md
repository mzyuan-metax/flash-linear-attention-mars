# PERF — 性能基准与优化台账

> 对照口径与实测绝对值记录处（§6A.15）。本仓为功能测试轮次（2026-12-24）：
> **本轮未做性能基准测试**（任务范围 = 功能测试闭环）；本文件记录已知性能
> 事实与后续基准的口径约定，避免空台账。

## 已知性能事实（非本轮实测，来源见根 AGENTS.md）

| 项 | 事实 | 口径 |
|---|---|---|
| GDN chunk bf16 K=128/256 | 本树 Triton 路径峰值性能低于厂商 native `fla_hpcc` 路径（native 无源码随附，不可移植） | 功能等价已验证（bf16 噪声级一致）；性能差为 native tile 管线优化缺失所致 |
| 首次运行 | 每 shape 首次触发 Triton JIT + autotune 多配置编译（分钟级） | 缓存后复跑秒级（`~/.triton/cache`） |
| fp32 大 tile 配置 | 多 kernel fp32 配置超 64KB smem / 4KB 每线程 private memory（launch 失败） | fp16/bf16 路径不受影响；配置空间已裁剪（AGENTS.md 适配清单第 5/6/11 项） |

## 后续基准口径约定

- 对照对象：本树 Triton 路径 vs 厂商 wheel（同机同 shape 同种子）；上游无
  官方性能基线，不强制相对基线。
- 记录项：吞吐/延迟绝对值 + 输入规模（B/T/H/HV/D）+ dtype + 卡数 + SDK 版本
  + 命令；原始数据入 `mars/benchmarks/`（当前未建——无性能数据可存）。
- 平台特性优化台账：本轮无性能优化项（STATIC_WARPS 修复属功能修复，
  记录于 AGENTS.md 适配清单第 11 项与 docs/PORT-HISTORY.md 转支持记录）。
