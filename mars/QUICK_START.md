# QUICK_START — 编译 / 验证 / 运行（Mars HTHPCC 真机）

> 根目录 README 对应三节只留可复制代码块；本文件收录完整步骤、环境参数与排错。
> 环境事实（SDK/工具链/wheelhouse）见 `ENV.md`；约束与踩坑见根 `AGENTS.md`。

## 1. 编译（纯 Python wheel，无需 GPU）

```bash
git clone https://github.com/mzyuan-metax/flash-linear-attention-mars.git
cd flash-linear-attention-mars
python3 setup.py bdist_wheel -d dist
# 可选：与发布 wheel 平台标签对齐（cp312）
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 \
    dist/flash_linear_attention-0.5.0+mars3.10.2.6torch2.13-py3-none-any.whl
```

- 构建机要求：Python 3.10+ 与 setuptools（含 `wheel` 模块）；无 GPU/工具链要求。
- 真机构建可用 `/opt/conda/bin/python`（3.12，自带 wheel 模块）；系统
  `/usr/bin/python3`（3.10）缺 wheel 模块时需先补装。
- 版本戳固定于 `setup.py`（`0.5.0+mars3.10.2.6torch2.13`）；`fla/__init__.py`
  的 `__version__` 保持上游值 `0.5.0`。

## 2. 安装（离线真机，独立 venv）

```bash
python3 -m venv --system-site-packages ~/venv-fla
# 依赖（离线 wheelhouse 口径；在线环境去掉 --no-index/--find-links）
WHEELHOUSE=/path/to/wheels bash mars/scripts/install_deps.sh
# 或手工：
~/venv-fla/bin/pip install --no-index --find-links "$WHEELHOUSE" \
    -r mars/requirements.txt
# 安装本包（离线、不解析依赖）
~/venv-fla/bin/pip install --no-index --no-deps \
    dist/flash_linear_attention-0.5.0+mars3.10.2.6torch2.13-cp312-cp312-linux_x86_64.whl
```

- 模型层（`fla.models`）需要 transformers 栈；op 级验证可省。
- 不要往共享 venv 里 pip install（独立 venv + `.pth` 借用基座
  site-packages 的模式见根 `AGENTS.md`）。

## 3. 验证（功能测试）

```bash
export HPCC_PATH=/opt/hpcc                 # 必须先于 import torch
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 # 大 kernel 首次 JIT 编译较慢
ht-smi | tail -12                          # 先确认目标卡空闲

# 一键三套件（算子数值对拍 + API 契约/冒烟 + native 门控/Triton 回退）
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh

# 追加上游 pytest 子集
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh --upstream

# 上游 pytest 全矩阵（逐文件超时隔离；PYTHON 必须指向装了 pytest 的 venv）
CUDA_VISIBLE_DEVICES=1 PYTHON=~/venv-fla/bin/python PER_FILE_TIMEOUT=600 \
    bash mars/tests/run_upstream.sh

# 单套件/单用例
~/venv-fla/bin/python mars/tests/test_ops_numeric.py --only gdn
~/venv-fla/bin/python mars/tests/test_api_contract.py --only modules
~/venv-fla/bin/python mars/tests/test_gating_fallback.py

# 厂商 wheel 对照（可选；需厂商参照 venv）
OUR_PYTHON=~/venv-fla/bin/python VENDOR_PYTHON=~/venv-fla-vendor/bin/python \
    bash mars/tests/vendor_compare.sh all
```

- 共享机纪律：GPU 任务经 `flock -w 7200 /path/to/.gpu-test.lock <cmd>` 排队；
  测试结束复核 `ht-smi` Process 段无残留（禁止 `pkill -f`）。
- 判据：vs 包内 naive torch 参考（或跨实现参考）err_ratio（float64 度量），
  分 dtype 阈值；通过用例 stderr 零 HCR/ht 报错。逐项结果见根 `AGENTS.md` §6。

## 4. 运行（Demo）

```bash
# 案例：GDN 算子 + GatedDeltaNet 模型生成（一案例一文件夹）
CUDA_VISIBLE_DEVICES=1 ~/venv-fla/bin/python mars/samples/gdn-demo/gdn_demo.py
```

- 算子级用法（chunk GDN 前向）与模型级用法（GatedDeltaNet generate）的完整
  代码见根 `README.md` 第 7 节；案例结果记录见 `mars/samples/gdn-demo/`。

## 5. 排错速查

| 现象 | 原因/规避 |
|---|---|
| `ImportError: cannot import name 'hpcc' from 'torch._inductor.config'` | `HPCC_PATH` 未在 import torch 前 export（脚本已自动处理） |
| `invalid configuration argument` | kernel 配置超 64-lane warp 1024 线程上限（num_warps=32 族）；见 AGENTS.md 适配清单第 5/11 项 |
| `memory size or pointer value too large to fit in 32 bit` | 误导性文案，真因常为 private memory 4KB/线程溢出；见 AGENTS.md 适配清单第 6 项 |
| `OutOfResources: shared memory ... 65536` | fp32 大 tile 超 64KB smem 硬件上限；改 fp16/bf16 |
| `htkwCreateQueueBlock ioctl ... timeout` | 目标卡有外部负载，排队等待，勿抢卡 |
| KDA chunk 反向 / chunk_dplr / chunk_rwkv7 / chunk_log_linear 编译失败 | hcTriton 工具链缺口（见 reports/ops-coverage.md 不支持清单），非本树缺陷 |
