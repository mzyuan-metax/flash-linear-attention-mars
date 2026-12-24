# mars/ 目录说明

本目录集中存放 flash-linear-attention-mars 移植工作的全部新增文件（上游源码树
`fla/`、`tests/`、`setup.py`、`pyproject.toml` 保持上游原始结构）。

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件（目录总说明） |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 对应三节只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/工具链/环境变量/wheelhouse 口径） |
| `PERF.md` | 性能基准与优化台账（对照口径 + 实测绝对值） |
| `PROMPT.md` | 完整提示词（根 README「提示词」节入口；结构化文档） |
| `README.orig.md` | 上游 README 备份（tag v0.5.0 原文） |
| `requirements.txt` | Python 依赖单一事实源（精确版本） |
| `docs/` | 项目文档：移植历史/已知问题/上游差异/同步追踪（docs/README.md 索引） |
| `reports/` | 五类覆盖率清单（本仓涉及：ops-coverage.md、api-coverage.md） |
| `ops/` | 算子级验证明细（测试脚本与报告） |
| `samples/` | Demo 案例（一案例一文件夹：入口 + 结果 + README） |
| `tests/` | 功能测试代码（一键运行：`bash tests/run_all.sh`） |
| `scripts/` | 依赖安装（install_deps.sh，离线感知）等脚本 |

维护本目录所依赖的技能（仅列名，技能不随仓推送）：`mars-hpcc-github`
（目录/文档/发布规范）、`mars-hpcc-offline-build`（离线真卡编译运行方法论）、
`mars-hpcc-flash-linear-attention`（项目专属约定）。

与根目录文档的分工：根 `README.md` = 仓库主入口（十节规范）；根 `AGENTS.md` =
约束/条件/过程描述与实机踩坑的标准载体（mars 版本标识与 SDK 版本号的仓内唯一
载体）；本目录 = 可复现的测试/脚本/文档资产。