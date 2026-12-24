# PORT-HISTORY — 版本移植记录

## 版本记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | fla v0.5.0（commit 3a9ce1c） | 3.10.2.6 | 厂商 wheel Python 面逐文件对齐（372 .py）+ native 扩展可选导入化 + bf16 归约 fp32 提升 + fi_chunk 返回 bug 修复 + 32-warp autotune 裁剪（18 文件）+ private memory 配置裁剪（activations/layernorm）+ FLALayer.get_max_length 补齐 | 无（autotune 配置为厂商调优保留） | op 级 vs 厂商 oracle 9/10（GDN bwd 厂商侧编译失败）；GDN 梯度 vs fp32 ≤5.1e-3；上游 pytest 子集 122/122；模型 E2E 3/3 | main / tag v0.5.0 |
| 2026-12-24 | 同上（功能测试轮） | 3.10.2.6 | STATIC_WARPS=32→16 修复（fused_kl_div / fused_linear_cross_entropy，见转支持记录）；mars/ 目录规范落地（tests/reports/docs/samples/scripts）；README 十节化 + GPU 型号清理 | 无 | 聚焦套件：算子 111 通过/0 失败（1 预期失败 + 6 缺口 + 5 跳过）；API 37/0（2 GAP）；门控 10/0；覆盖率 算子 29/32、API 253/255 | main |

## 转支持记录（§5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| FusedKLDivLoss / FusedLinearCrossEntropyLoss（fla.modules） | 2026-12-24 功能测试轮初测（invalid configuration argument） | 2026-12-24 同轮 | 两文件硬编码 `STATIC_WARPS = 32`（非 AMD 分支），64-lane warp 下 2048 线程 > 1024 上限；与 12-19 批次的 32-warp autotune 裁剪同族，但这两处是常量而非 autotune 列表，未被当时批量扫描覆盖 | `STATIC_WARPS = 16`（fla/modules/fused_kl_div.py:22、fla/modules/fused_linear_cross_entropy.py:35） | 真卡前向+反向有限性通过（api 契约套件复跑 37/0） | 本轮 test/fix 提交 |
