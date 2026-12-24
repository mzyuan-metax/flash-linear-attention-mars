# PORT-HISTORY — 版本移植记录

## 版本记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | fla v0.5.0（commit 3a9ce1c） | 3.10.2.6 | 厂商 wheel Python 面逐文件对齐（372 .py）+ native 扩展可选导入化 + bf16 归约 fp32 提升 + fi_chunk 返回 bug 修复 + 32-warp autotune 裁剪（18 文件）+ private memory 配置裁剪（activations/layernorm）+ FLALayer.get_max_length 补齐 | 无（autotune 配置为厂商调优保留） | op 级 vs 厂商 oracle 9/10（GDN bwd 厂商侧编译失败）；GDN 梯度 vs fp32 ≤5.1e-3；上游 pytest 子集 122/122；模型 E2E 3/3 | main / tag v0.5.0 |
| 2026-12-24 | 同上（功能测试轮） | 3.10.2.6 | STATIC_WARPS=32→16 修复（fused_kl_div / fused_linear_cross_entropy，见转支持记录）；mars/ 目录规范落地（tests/reports/docs/samples/scripts）；README 十节化 + GPU 型号清理 | 无 | 聚焦套件：算子 111 通过/0 失败（1 预期失败 + 6 缺口 + 5 跳过）；API 37/0（2 GAP）；门控 10/0；覆盖率 算子 29/32、API 253/255 | main |
| 2026-12-24 | 同上（功能测试收尾轮） | 3.10.2.6 | 无源码改动：gdn-demo 真机输出入 `mars/samples/gdn-demo/results.txt`（ALL OK）；上游 pytest 14 文件子集矩阵结果入 `mars/reports/ops-coverage.md` 补充轨道；技能反哺记录（本节「反哺去向」） | 无 | 上游矩阵 14 文件：371 通过 / 40 失败 / 15 跳过（失败 = fp16 chunk 路径待深挖缺口面 + KDA 已知缺口复确认 + split-resume 1 例；详见矩阵小节定性）；demo 算子+模型 ALL OK | main |

## 转支持记录（§5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| FusedKLDivLoss / FusedLinearCrossEntropyLoss（fla.modules） | 2026-12-24 功能测试轮初测（invalid configuration argument） | 2026-12-24 同轮 | 两文件硬编码 `STATIC_WARPS = 32`（非 AMD 分支），64-lane warp 下 2048 线程 > 1024 上限；与 12-19 批次的 32-warp autotune 裁剪同族，但这两处是常量而非 autotune 列表，未被当时批量扫描覆盖 | `STATIC_WARPS = 16`（fla/modules/fused_kl_div.py:22、fla/modules/fused_linear_cross_entropy.py:35） | 真卡前向+反向有限性通过（api 契约套件复跑 37/0） | 本轮 test/fix 提交 |

## 反哺去向（§0.10 追溯）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-24 | ① 项目技能 | `mars-hpcc-flash-linear-attention` | 功能测试闭环结论（三套件 111/0 + 37/0 + 10/0；算子 29/32=90.6%、API 253/255=99.2%；STATIC_WARPS 转支持）+ 新坑 8 条（STATIC_WARPS 常量扫描教训、shfl.sync 新命中面 chunk_dplr/chunk_rwkv7、chunk_log_linear PassManager 缺口、moba/deltaformer 外部 flash-attn 依赖、mean_pooling 上游缺陷、公共 API kwargs 不转发、RWKV6/7 层 LAPACK 缺口、KDA g 形状契约）。更新稿：工作区 `skill-update-SKILL.md`（维护代理应用，与本节互链） |
| 2026-12-24 | ② 平台技能候选 | `mars-hpcc-dev-cpp`（或 `mars-hpcc-gpu-specs` 编译器缺口节） | `hpcc.shfl.sync` 未注册缺口经 **≥2 项目复现晋升平台级**：flash-kda-mars（KDA chunk intra，12/12 autotune 配置全灭）+ 本项目（`chunk_dplr_delta_rule` fp32/fp16、`chunk_rwkv7` fp32/bf16）。编译失败报错 `custom op 'hpcc.shfl.sync' is unknown`（MLIR→LLIR 翻译层未注册）；触发面 = bf16/fp32 tile 乘积 feeding `tl.trans`/`tl.dot` 的布局转换，**非 chunk 家族普遍问题**（GDN chunk 全系编译通过，真卡实证）；无源码级稳定绕法 → 规避 = 路线选择（Triton 回退 / fla fused_recurrent 内核）。已登记 `mars-hpcc-dev-cpp`「待验证 / 已知缺口」节（2026-12-24）；另注：`mars-hpcc-offline-build` 已知坑节「chunk 型 kernel 全灭」旧表述范围偏宽（GDN chunk 全系实证可编译），建议应用时一并修订 |
| 2026-12-24 | ③ 总规范 | （无） | 本轮无 `mars-hpcc-github` 总规范改动建议 |

## 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-24 | 全树红线（audit.sh） | main 收尾增量（results.txt / 矩阵小节 / 反哺记录） | AUDIT PASS | 零真命中（禁串仅自然词误报，脚本已过滤） | 放行推送 |
