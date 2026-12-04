# Solver Agent Benchmark

面向物理求解器 coding agent 和 harness 的 Harbor 基准，目前有 S01–S06 六个可运行的 RL 环境。每个 episode 中，agent 在隔离的容器里修改或实现求解器；提交冻结后，独立的 verifier 在干净的环境中重放场景，从轨迹复算物理指标，给出一次 0–1 的终局奖励。Agent 的自述不计分。

| 环境 | 引擎 / 后端 | 运行预算 | 交付 |
| --- | --- | --- | --- |
| S01 1.0.0 | Newton 1.8.0 · SolverSemiImplicit · Warp CPU | 2 CPU、2 GiB、agent 60 分钟 | [任务卡与评分](tasks/S01/README.md) · [验收结果](results/S01/README.md) |
| S02 0.2.0 | Newton 1.8.0 · SolverMuJoCo · XPBD 点云 | 2 CPU、2 GiB、agent 60 分钟 | [任务卡与评分](tasks/S02/README.md) · [抓放结果](results/S02/README.md) |
| S03 0.1.0 | NumPy · 二维滑块与摩擦接触 | 2 CPU、2 GiB、agent 60 分钟 | [失败步回滚](tasks/S03/README.md) · [四种回滚实现的验收结果](results/S03/README.md) |
| S04 1.1.0 | Newton 1.8.0 · SolverVBD · 粒子与旋转、曲面刚体接触 | 2 CPU、2 GiB、agent 120 分钟 | [任务卡与评分](tasks/S04/README.md) · [Harbor 验收结果](results/S04/README.md) |
| S05 2.0.0 | Newton 1.8.0 · SolverXPBD · GPU 上的网格 SDF 接触 | 4 CPU、8 GiB、1 块 NVIDIA GPU、agent 120 分钟 | [任务卡与评分](tasks/S05/README.md) · [Harbor 验收结果](results/S05/README.md) |
| S06 0.6.0 | 从零实现 · 增量势能刚体求解器 · SDF 接触 · GPU | 4 CPU、16 GiB、1 块 NVIDIA GPU、agent 120 分钟 | [任务卡与评分](tasks/S06/README.md) · [Harbor 验收结果](results/S06/README.md) |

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

## 用自己的 agent 跑 rollout

任务的 agent 容器在 compose 里断网（`network_mode: none`），装好的 agent 连不上模型 API。正式 rollout 先生成一份副本，改由 Harbor 的网络策略控制：agent 只能访问你放行的主机，verifier 全程断网。任务、测试和评分原样复制，不做改动。

```bash
python scripts/make-rollout-copy.py tasks/S05 runs/rollout-tasks
harbor run --yes -p runs/rollout-tasks/S05 -e docker \
  -a <agent> -m <模型> --allow-agent-host <模型 API 的主机> \
  --jobs-dir runs --job-name s05-<名字>
```

- **agent**：Harbor 支持的 agent 都可以用（`-a codex`、`-a claude-code` 等），凭证按所用 agent 的要求用 `--ae KEY=VALUE` 传入。
- **放行的主机**：只放行模型 API 和登录需要的主机。我们自己的 codex rollout 用 ChatGPT 登录，放行的是 `chatgpt.com` 和 `auth.openai.com`。
- **agent 的安装**：断网的容器里不能在线安装 agent。我们的做法是把本机 codex 的静态二进制只读挂进容器，加上 `--ak skip_install=true`，挂载写在 `--extra-docker-compose` 指定的文件里，模板见 [scripts/codex-mounts.example.yaml](scripts/codex-mounts.example.yaml)。
- **GPU**：S05 需要一块 NVIDIA GPU 和 NVIDIA Container Toolkit。
- **结果**：每个 trial 的 `verifier/score.json` 记录逐场景的原始指标、分项和奖励，`verifier/reward.txt` 是 0–1 奖励。每次独立试验请用新的 job 名。
- **对照**：各任务的验收结果页记录了 Oracle、NOP 和我们的 rollout 分数。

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
