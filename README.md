# Solver Agent Benchmark

面向物理求解器 coding agent 和 harness 的 Harbor 基准。第一个可运行的 RL 环境是 **S01 接触摩擦稳定性 v1.0.0**。Agent 修改 Newton 1.8.0 源码，独立 verifier 重放斜面保持、水平自由滑停和双向推块，并返回连续终局奖励。

| 环境 | 引擎 / 后端 | 运行预算 | 交付 |
| --- | --- | --- | --- |
| S01 | Newton 1.8.0 · SolverSemiImplicit · Warp CPU | 2 CPU、2 GiB、agent 60 分钟 | [任务卡与评分](tasks/S01/README.md) · [验收结果](results/S01/README.md) |
| S02 | Newton 1.8.0 · SolverMuJoCo · XPBD 点云 | 2 CPU、2 GiB、agent 60 分钟 | [任务卡与评分](tasks/S02/README.md) · [抓放结果](results/S02/README.md) |
| S03 | NumPy · 二维滑块与摩擦接触 | 2 CPU、2 GiB、agent 60 分钟 | [失败步回滚](tasks/S03/README.md) · [四种回滚实现的验收结果](results/S03/README.md) |
| S04 | Newton 1.8.0 · SolverVBD · 粒子与旋转、曲面刚体接触 | 2 CPU、2 GiB、agent 120 分钟 | [任务卡与评分](tasks/S04/README.md) · [本地验收结果（Harbor 待跑）](results/S04/README.md) |
| S05 | Newton 1.8.0 · SolverXPBD · GPU 上的网格 SDF 接触 | 4 CPU、8 GiB、1 块 NVIDIA GPU、agent 120 分钟 | [任务卡与评分](tasks/S05/README.md) · [本地验收结果（Harbor 待跑）](results/S05/README.md) |

## 开始运行

在 Linux x86-64 或 WSL2 上准备 Python 3.12、Docker Engine 和 Compose v2。首次构建需联网。以下命令从仓库根目录运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-harbor.lock
harbor lint --select ALL tasks/S01
harbor run --yes -p tasks/S01 -e docker -a nop --jobs-dir runs --job-name s01-stock
harbor run --yes -p tasks/S01 -e docker -a oracle --jobs-dir runs --job-name s01-reference
```

默认 seed 可复现发布校准结果。使用私有种子时仅向 verifier 传入 `S01_SEED`。完整的源码提交、回放轨迹、物理指标和分数保存在各 trial 下。每次独立试验请使用新的 job 名称。

运行 `python scripts/package-s01.py` 可生成独立 Harbor 任务归档及 SHA-256 校验文件。解压后的 `S01/` 可直接用作 `harbor run -p` 的输入。早期的[测量沙箱](tasks/s01-contact-friction/README.md)、[三种对照和切向历史参考解](references/s01-contact-history/README.md)及[研发规划](Solver%20RL%20Env%20研发与交付规划.md)随仓库保留。

## 原开发机的本地工具

下文记录原 WSL 开发环境；通用安装和正式版入口见上方。

## 运行自检

在本机 PowerShell 中执行以下命令。首次启动 WSL 后，脚本会按需启动本项目的 rootless Docker 服务。

```powershell
Set-Location -LiteralPath 'D:\solver agent'
wsl.exe -d Ubuntu -- bash scripts/smoke.sh
```

脚本先用 Harbor 全量静态规则检查任务，再分别运行 Oracle 和 NOP。两个 trial 均从初值 0 开始，只有 Oracle 会把标量方程的答案改为 3。独立 verifier 读取 Harbor 传递的提交文件。脚本核对 runner 的 JSON 和 verifier 写出的 reward 文件，任一 trial 异常或得分不符都会使自检失败。

| 对照 | 提交 | 预期 reward |
| --- | --- | --- |
| Oracle 参考解 | 3 | 1 |
| NOP 空提交 | 0 | 0 |

每次复跑生成独立的 `runs/smoke-*/` 目录，内含两组任务配置、trial 日志、实际提交和评分。

## 本机配置

| 项目 | 已验证配置 |
| --- | --- |
| 系统 | WSL2 Ubuntu 24.04.4，x86_64，Python 3.12.3 |
| Runner | Harbor 0.27.0，task schema 1.4，Python 依赖见 [requirements-harbor.lock](requirements-harbor.lock) |
| 容器 | Rootless Docker 29.10.1，Compose 2.40.3，Buildx 0.30.1 |
| 任务镜像 | Debian bookworm-slim，agent 和 verifier 的 Dockerfile 固定同一个 amd64 基础镜像 digest |
| 自检资源声明 | 两个环境各 1 CPU、256 MB，agent 和 verifier 执行超时各 30 秒。自检无需模型密钥 |
| GPU | WSL 可识别 RTX 5070 Laptop GPU，显存 8151 MiB，驱动 573.22。容器内 CUDA 和 GPU 仿真待验证 |

Harbor 虚拟环境、Docker 二进制、插件和镜像数据位于 WSL 用户的 `~/.local/share/solver-rl-env/` 下。WSL 内安装了 `uidmap`、`slirp4netns`、`iptables` 及其依赖。入口 [scripts/harbor.sh](scripts/harbor.sh) 连接项目专用的 Unix socket。同一入口可用来检查后续题目的配置。

```powershell
wsl.exe -d Ubuntu -- bash scripts/harbor.sh lint --select ALL tasks/environment-smoke
wsl.exe -d Ubuntu -- bash scripts/harbor.sh task schema
```

本机 WSL 内核未提供 Harbor 动态网络策略依赖的 `CONFIG_NFT_FIB_INET`。此任务的 agent 与 verifier 均通过 Compose 的 `network_mode: none` 固定断网，参考解和评分脚本各自检查容器只有回环网卡。正式任务如果需要模型联网或域名白名单，还要单独验证该策略。
