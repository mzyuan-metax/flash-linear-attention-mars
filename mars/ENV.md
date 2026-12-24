# ENV — 离线真机环境快照

> 本文件记录编译/验证复现所需的环境事实（不含内网 IP/凭据）。约束与踩坑见根
> `AGENTS.md`。快照日期：2026-12-24。

## 硬件

- Mars GPU ×2（htcore1000 架构，64-lane warp，64KB shared memory/块，
  1024 线程/块上限，private memory 4KB/线程系统级上限）。
- 功能测试用单卡即可（GPU 编号以 `ht-smi` 实际输出为准）。

## 软件栈

| 组件 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK | 3.10.2.6 | `/opt/hpcc`（htcc 工具链 + hc_runtime + 驱动配套） |
| torch（hcPyTorch） | 2.13.1+torch2.13.1.hpcc3.10.2.6 | `USE_HPCC = bool(os.getenv("HPCC_PATH"))`——HPCC_PATH 必须先于 import torch |
| triton（hcTriton） | 3.6.0+mars3.10.2.6 | JIT 缓存 `~/.triton/cache`；autotune 结果可经 `FLA_CACHE_RESULTS=1` 持久化 |
| Python | 3.12（conda base / venv） | 构建机可用 3.10+（纯 Python wheel） |
| transformers | 5.22.2 | 模型层 import 链（op 级验证可省） |
| einops / numpy / pytest | 0.8.2 / 2.5.5 / 9.2.0 | 运行/测试依赖 |

## 环境变量（验证/编译运行口径）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib:/opt/hpcc/lib64
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
```

- `HPCC_PATH` 缺失时 torch 走非 hpcc 路径（inductor config 无 `hpcc` 属性，
  import 期即报错）——所有测试脚本在文件头自动 export（先于 import torch）。
- `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT`：大 kernel 首次 JIT/autotune 编译可能较慢，
  默认 1200s。

## venv 布局（真机既有）

| venv | 用途 |
|---|---|
| `~/venv-fla` | 本树 wheel 安装物（`--system-site-packages` 借用基座 site-packages；`.pth` 指向基座） |
| `~/venv-fla-vendor` | 厂商参照 wheel（只读对照，含 native `fla_hpcc` 扩展） |
| `~/fa-venv` | 基座（torch/triton/transformers 栈） |

## wheelhouse / 依赖来源

- 离线安装：`pip install --no-index --find-links <wheelhouse> -r mars/requirements.txt`
  （wheelhouse 路径以真机实际为准，不在本文件记录内网路径）。
- 在线环境：直接 `pip install -r mars/requirements.txt`。
- 本包构建：`python3 setup.py bdist_wheel -d dist`（纯 Python，无 cu-bridge、
  无 GPU 要求）。
