# UPSTREAM-TRACK — 上游同步追踪

> 官方上游（fla-org/flash-linear-attention）main/tag 的新版本追踪（§6A.17）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-19 | tag v0.5.0（commit 3a9ce1c） | 基线导入（孤儿单提交）；厂商 wheel Python 面对齐 | op 级 vs 厂商 oracle 通过（12-19 数据） | main / tag v0.5.0 |
| 2026-12-24 | 同上 | 功能测试轮（无上游同步；STATIC_WARPS 修复 + mars/ 规范） | 聚焦套件 算子 111/0/1/6/5、API 37/0、门控 10/0 | main |

> 注：本仓当前为单分支（main 承载 v0.5.0 移植线）。若后续按 §1A 拓扑拆分
> main（跟上游 main）与版本分支，需先与用户确认目标 tag（tag 分支不自动移植）。
