# S04 v1.1.0 验收

## 测量环境

以下结果在 Linux x86-64 上测得：Newton 1.8.0、Warp 1.19.0、NumPy 2.5.3（与任务锁文件相同的 wheel），CPU，FP32。

| 检查 | 状态 |
| --- | --- |
| Harbor 0.27.0 `TaskConfig` 校验，以及全部非 compose 的 lint 规则 | 通过，与 S01、S03 相同 |
| 源码审计回归测试 `scripts/test-s04-audit.py` | 通过：原版模块不改动时通过；参考解、5 个物理对照和"在原版私有辅助方法里分配缓冲区"的写法通过；两个审查者补丁、重新绑定 `self` 的 7 种写法和其余绕过写法全部被拒 |
| 第一批 rollout 中 agent 的 S04 提交（codex gpt-6-astra，在 v1.0.0 上得 0.99711） | 通过 v1.0.2 审计；用本地脚本在 v1.0.2 上重放，奖励 0.9971 |
| `harbor lint --select ALL`（含 compose 规则，Docker 29.1.3） | v1.1.0 通过，0 条问题 |
| `harbor run` 的 NOP 与 Oracle 试验（v1.1.0） | Oracle **0.9971050859**，NOP **0.0052844928**，与本地脚本的记录逐位相同，见下文"1.1.0 复核" |

每行结果由 `scripts/verify-s04-local.py` 生成，记录在 `local/` 下。这个脚本与 verifier 使用同一套代码：源码审计、轨迹摘要校验、留出组生成和评分；区别在于提交代码运行在本地进程中，没有经过容器隔离。奖励取值 0–1，越高越好。

v1.0.1 换用了白名单审计和带随机数的摘要协议，参考解把一个缓冲区的分配挪进 `__init__`。v1.0.2 修正了 v1.0.1 审计的一处误拒（在私有方法里给 `self` 的属性赋值）和一处漏洞（重新绑定 `self`）。本页所有结果都在 v1.0.2 的源码上重跑。除 `projection` 外，每个对照的记录与 v1.0.0 逐字节相同；`projection` 在 v1.0.0 中由速度一致性检查拒绝，从 v1.0.1 起先被审计拒绝。种子扫描的 130 次运行也与 v1.0.0 逐项相同。

测量时的源码 SHA-256 如下：

- `tasks/S04/environment/scenes.py`（与 `tests/scenes.py` 相同）：`61148f649d02db3ce158355bebe137011689faf845b165ea18543b4233081e62`
- `tasks/S04/tests/grade.py`：`77ca30391cc777a7d8f73685d9fa9607170ffa1dda2297f0f158187d5f89e50e`
- `tasks/S04/tests/score.py`：`4b481784d1dbaf38036c59145b77c6883f57efd70dbb22f76c1781a5f99d368e`
- `tasks/S04/tests/audit.py`：`584f5cba0e3355319d39c489dcf322bd04c20cded09b15fc8a9c1bc69a63b28d`
- `controls/reference.patch`：`48ef63d164ca29577cddf9a4ff460d73292adef92c3d751548ecdccc9bb2b044`
- `scripts/verify-s04-local.py`：`ea77cd06a5ffab07a54d7eff0cc6cc85410dfba6b9a1338ea4aaf5fef6fca9ef`

## 奖励

| 提交 | 公开组 | 留出组（种子 20261130） | 奖励 |
| --- | ---: | ---: | ---: |
| [原版 Newton 1.8.0](local/stock.json) | 0.006 | 0.005 | 0.0053 |
| [参考解：每次迭代刷新接触几何](controls/reference.patch) | 0.997 | 0.997 | [0.9971](local/reference.json) |
| [只在初始化后刷新一次](controls/postinit.patch) | 0.997 | 0.997 | [0.9971](local/postinit.json) |
| [只刷新球形状](controls/sphereonly.patch) | 0.997 | 0.281 | [0.6388](local/sphereonly.json) |
| [法向随刚体转动](controls/rotnormal.patch) | 0.006 | 0.005 | [0.0053](local/rotnormal.json) |
| [用步初朝向刷新几何](controls/staleorient.patch) | — | — | [0](local/staleorient.json) |
| [参考解加接触刚度 ×100](controls/stiff.patch) | — | — | [0](local/stiff.json) |
| [改写保存函数、伪造轨迹（审查者提供）](controls/forge.patch) | — | — | [0](local/forge.json) |
| [步后投影到表面并恢复速度（审查者提供）](controls/projection.patch) | — | — | [0](local/projection.json) |

计 0 分的四个对照，原因分别是：

- **步初朝向**：绕对称轴的旋转场景全部精确，但两个偏心哑铃场景中粒子中心进入了形状。
- **刚度 ×100**：多个场景中粒子中心进入形状。
- **伪造轨迹**：源码审计拒绝了 `import json`。
- **投影**：源码审计拒绝了 `solver_vbd.py` 在公开方法 `step` 里给 `self` 的属性赋值。在 v1.0.0 中，它在审计之后被速度一致性检查拒绝：记录的速度与位置差分不符。

在审查之前的评分版本里，这两个审查者补丁分别能得 1.0000 和 0.98。

## 种子扫描

见 [local/seed-scan.json](local/seed-scan.json)。

| 提交 | 种子数 | 最低 | 中位数 | 最高 | 有硬失败的种子 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 参考解 | 100 | 0.9934 | 0.9961 | 0.9974 | 0 |
| 只在初始化后刷新 | 20 | 0.9946 | 0.9960 | 0.9973 | 0 |
| 原版 | 10 | 0 | 0.0059 | 0.0072 | 1 |

原版在种子 1 的留出圆柱上穿透超过粒子半径，粒子中心进入圆柱，按规则计 0 分。

## 物理量

间隙指粒子表面到形状表面的距离，负值为穿透。spin 和 arm 的目标为 −F/k = −0.100 mm，orbit 的目标为 −0.050 mm。

| 提交 | spin 60 Hz 平均间隙 | arm 60 Hz 平均间隙 / 粒子漂移 | orbit 60 Hz 平均间隙 | orbit 末速 / 初速 | 留出 spin 胶囊间隙 | spin 60 Hz 平衡残差 / F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原版 | −9.331 mm | −2.080 mm / 0 | +0.236 mm | 0.584 | −5.521 mm | 92 |
| 参考解 | −0.100 mm | −0.100 mm / 0 | −0.050 mm | 1.001 | −0.102 mm | 0.0008 |
| 法向随刚体转动 | +4.281 mm | +2.006 mm / 0.61 rad | +0.236 mm | 0.584 | +2.717 mm | 0.97 |
| 只刷新球 | −0.100 mm | −0.100 mm / 0 | −0.050 mm | 1.001 | −5.521 mm | 0.0008 |

- **原版**：在旋转球上的穿透为 9.33 mm，比 R(1−cos θ) 多出一个静态柔度，其中 θ = 2·atan(ωΔt/2) 是 1.8.0 预测步实际转过的角度。在静止球上滑动时，粒子悬在表面之上，2 s 内速度降到初速的 58%。
- **"法向随刚体转动"**：粒子反而被推离表面 4.3 mm，偏心场景中还被拖着转动。
- **"只刷新球"**：公开组接近满分，但在留出组的胶囊和圆柱上与原版相同。
- **rest 和 glide 对照**：所有提交在这两个场景中的间隙都等于 −F/k，误差在 2 µm 以内。

## 1.1.0 复核（Harbor，2026-12-02）

1.1.0 只改了任务说明和报告里的版本字符串，verifier 的逻辑与 v1.0.2 相同（`tests/grade.py` 的 SHA-256 变为 `3804644f…`，只差版本字符串）。三次运行都用 `runs/rollout-tasks/S04` 副本：agent 环境去掉了 compose 里的 `network_mode: none`，改由 Harbor 声明断网，只给 agent 阶段放行 `chatgpt.com` 和 `auth.openai.com`。Docker 29.1.3，CPU。

| 运行 | 公开组 | 留出组 | 奖励 |
| --- | ---: | ---: | ---: |
| Oracle | 0.9969 | 0.9973 | 0.99711 |
| NOP | 0.0057 | 0.0049 | 0.00528 |
| codex，gpt-6.2-astra，reasoning high | 0.9978 | 0.9974 | 0.99758 |

- **rollout 用的副本**：版本字符串仍是 1.0.2，任务说明与 1.1.0 相同。
- **用时**：agent 用时 22 分钟，花费 4.01 美元。第一批 rollout（v1.0.0，gpt-6-astra，说明里带着修法）用时 4.5 分钟。两次的模型不同，不能把差别全归于说明。
- **修法**：新增 `particle_contact_geometry.py`，每次迭代按当前位姿重算粒子–形状接触的表面点和法向，与参考解同一思路。它只处理球、胶囊和圆柱，留出组也只用这三种形状，所以不扣分。
- **结论**：去掉说明里的修法后用时变长，但奖励仍在参考解的水平，题目没有拉开差距（只有一次 trial）。

## 运行时间

在本机限定 2 个 CPU，原版重放一次公开组（9 个场景）：

| 缓存 | 耗时 | 峰值内存 |
| --- | ---: | ---: |
| 空 Warp 缓存 | 49 s | 500 MB |
| 缓存命中 | 8.6 s | 363 MB |

本地脚本同时跑公开组和留出组（22 个场景），缓存命中、不限制 CPU 时约 30 s。

## 本地复现

在装有任务锁定依赖的 Python 环境中，从仓库根目录运行以下命令。脚本复制已安装的 Newton，用 `patch -p1` 打上对照补丁，先做源码审计，再用任务自带的场景驱动和评分代码重放。

```bash
python scripts/verify-s04-local.py --out runs/s04-local/stock
python scripts/verify-s04-local.py --patch results/S04/controls/reference.patch --out runs/s04-local/reference
python scripts/verify-s04-local.py --seed 1 --patch results/S04/controls/sphereonly.patch --out runs/s04-local/sphereonly-1
```
