# PROMPT.md — flash-linear-attention-mars 完整提示词

> 结构化操作文档（供 AI agent / 开发者复制执行）。README「提示词」节为精简版，
> 本文件为完整版与约束。项目约定与实机坑详见仓库根 `AGENTS.md`。

## 0. 适用范围

在 **Mars HTHPCC 真机**（air-gapped，离线）上安装、验证 flash-linear-attention-mars
（fla 0.5.0 的纯 Python + Triton 移植树）。全程按序执行、每步报告结果、失败即止。

## 1. 提示词（精简版入口）

```text
在 Mars HTHPCC 真机环境安装并验证 flash-linear-attention-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：ht-smi 查 GPU 空闲；/opt/hpcc 在位；HPCC_PATH 已 export；
2. 获取源码：git clone https://github.com/mzyuan-metax/flash-linear-attention-mars.git；
3. 构建：python3 setup.py bdist_wheel -d dist（纯 Python wheel，无需 GPU）；
4. 安装：独立 venv + pip install --no-index --no-deps <wheel>（依赖经 mars/scripts/install_deps.sh 离线安装）；
5. 运行验证：bash mars/tests/run_all.sh（算子数值对拍 + API 契约 + 门控/回退），
   测试前后 ht-smi 复核 GPU 无残留进程。
```

## 2. 环境检测

```bash
ht-smi | tail -12                      # GPU 空闲确认（Process 段无进程）
ls /opt/hpcc                           # HTHPCC SDK 在位
export HPCC_PATH=/opt/hpcc             # 必须先于 import torch（Mars torch 据此启用 hpcc 后端）
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200   # 大 kernel 首次 JIT 编译可能较慢
```

约束：
- `HPCC_PATH` **必须早于** `import torch`（torch 导入期读取，晚设无效）。
- 测试统一使用一张空闲卡（如 `CUDA_VISIBLE_DEVICES=1`），经
  `flock -w 7200 /home/test/.gpu-test.lock <cmd>` 排队，不抢卡。
- 共享机纪律：测试结束复核 `ht-smi` Process 段无本任务残留；禁止 `pkill -f`。

## 3. 源码获取与构建

```bash
git clone https://github.com/mzyuan-metax/flash-linear-attention-mars.git
cd flash-linear-attention-mars
python3 setup.py bdist_wheel -d dist
# 可选：与发布 wheel 平台标签对齐
python3 -m wheel tags --python-tag cp312 --abi-tag cp312 \
    --platform-tag linux_x86_64 dist/flash_linear_attention-*.whl
```

本包无 AOT 编译产物；全部 GPU kernel 为 Triton JIT，首次调用经 hcTriton 即时编译
（`~/.triton/cache` 缓存，autotune 首轮多配置编译属预期行为）。

## 4. 安装（离线真机）

```bash
# 独立 venv（不污染共享环境）
python3 -m venv --system-site-packages ~/venv-fla
# 依赖（离线 wheelhouse；在线环境可直接 pip install -r）
bash mars/scripts/install_deps.sh
# 安装本包（离线、不解析依赖）
~/venv-fla/bin/pip install --no-index --no-deps dist/flash_linear_attention-*.whl
```

运行依赖：Mars 版 torch（hcPyTorch）+ hcTriton + einops；`fla.models` 模型层另需
transformers（精确版本见 `mars/requirements.txt`）。

## 5. 运行验证（功能测试）

```bash
# 一键：算子数值对拍 + API 契约/冒烟 + native 门控/Triton 回退
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
# 追加上游 pytest 矩阵子集（vs naive fp32 参考）
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh --upstream
# 厂商 wheel 对照（可选，需厂商参照 venv）
OUR_PYTHON=~/venv-fla/bin/python VENDOR_PYTHON=~/venv-fla-vendor/bin/python \
    bash mars/tests/vendor_compare.sh all
```

判据：vs 包内 naive torch 参考（或跨实现参考）err_ratio = RMS(diff)/RMS(ref)，
分 dtype 阈值（fp32 5e-3 / fp16 1.5e-2 / bf16 2.5e-2，反向放宽）；通过用例
stderr 零 HCR/ht 报错。覆盖率清单见 `mars/reports/`，逐项数据见 `AGENTS.md`。

## 6. 已知约束（验证前须知）

- 本树不含厂商 native 加速扩展 `fla_hpcc`（无源码随附）：GDN chunk 管线全走
  等价 Triton 回退路径（`is_hpcc_kernel_capable` 门控 + `_FLA_HPCC_AVAILABLE` 旗标），
  功能等价、峰值性能低于 native 路径。
- KDA chunk 反向在 hcTriton 上存在 MLIR→LLVM 转换缺口（上游栈问题）；
  KDA 可用路径 = chunk 前向 + fused_recurrent 前向。
- torch.compile 不可用（平台 inductor 缺口）；本库常规路径不依赖。
- 多卡 context-parallel（`fla/ops/cp/`）路径需多卡环境与额外依赖，未纳入单卡验证面。