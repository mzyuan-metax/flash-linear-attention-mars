# ops/ — 算子级验证明细

本目录为算子库类型的明细落点（§6A.9）。本仓算子级验证的**测试脚本**统一在
`mars/tests/`（§5A 一键运行口径），本目录存放明细索引与产物说明：

| 明细 | 位置 |
|---|---|
| 算子数值对拍脚本（32 族 + 通用原语） | `mars/tests/test_ops_numeric.py` |
| 覆盖率总结清单（四态） | `mars/reports/ops-coverage.md` |
| 逐项真卡数据（err_ratio/判据/环境） | 根 `AGENTS.md` §6 验证状态 |
| 上游 pytest 矩阵（vs naive fp32 参考） | `tests/ops/`（上游原样）+ `mars/tests/run_upstream.sh` 驱动 |
| 厂商 wheel 对照（oracle dump/compare） | `tests/mars/oracle_dump.py` / `oracle_compare.py` + `mars/tests/vendor_compare.sh` |

运行方式见 `mars/QUICK_START.md` 第 3 节。
