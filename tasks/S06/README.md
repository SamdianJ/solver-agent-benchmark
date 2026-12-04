# S06 · 从零实现能量变分刚体求解器

这是 Harbor 0.27.0 的单步代码研发环境，版本 0.6.0，难度 L4。

- **任务**：agent 在 /work/solver 中从零写一个刚体求解器，支持 box、ball、capsule、prism 和 mesh 五种形状，用 SDF 检测接触，带库仑摩擦，在 GPU 上运行。
- **方法**：规定用增量势能（能量变分）的隐式积分。
- **题面不给提示**：只给方法、物理要求、接口和适用范围，不给任何症状。坑埋在隐藏的场景族里。
- **交卷**：agent 在沙箱里编辑和试跑；提交冻结后只发一次终局奖励。

## 来源

- **问题来源**：题目里的坑来自 lightwheel 求解器（一个增量势能接触求解器）开发中真正遇到过的问题。
- **出题思路**：参照 WorldSolver（arXiv:2610.08720），不针对单个缺陷出题，而是要求 agent 写出一个完整的求解器，再用一组隐藏的场景族检查它有没有考虑到这一领域的已知陷阱。
- **为什么要 `potential()`**：第一版只按轨迹评分，一个 agent 写出了投影 Gauss–Seidel 求解器，拿了 0.90，可它解的不是题目要的变分问题。所以本题要求求解器暴露 `potential()`，由 verifier 自己做全局 Newton，核对它确实在解规定的问题。

## 启动

```bash
harbor lint --select ALL tasks/S06
harbor run --yes -p tasks/S06 -e docker -a nop --jobs-dir runs --job-name s06-stock
harbor run --yes -p tasks/S06 -e docker -a oracle --jobs-dir runs --job-name s06-dummy
```

- **公开版不含参考解**：`-a oracle` 装的是一个自由落体示例求解器（没有接触，也没有 `potential()`），只用来检查收集和评分流程，得分约为 0。参考解的得分见[验收结果](../../results/S06/README.md)。
- **用自己的 agent 跑 rollout**：见仓库 README 的"用自己的 agent 跑 rollout"一节。
- **主机要求**：与 S05 相同。
  - NVIDIA GPU，驱动支持 CUDA 12 或更高版本，并装有 NVIDIA Container Toolkit；
  - Warp 1.19.0 使用 CUDA 12 构建（`+cu12`），Newton 1.8.0，依赖全部按 sha256 锁定。
- **资源**：
  - agent 限时 7200 s；agent 和 verifier 各 4 CPU、16 GB 内存、1 块 GPU，容器断网；
  - verifier 总限时 5400 s，每个场景的每次回放限时 300 s；
  - 参考解完整评分约 8.5 分钟。

## 题目要点

完整题面见 [instruction.md](instruction.md)。

- **方法**：每步求 E = 惯性项 + 重力 + 接触势能 + 摩擦耗散势的极小点，用 Newton 法或其变体求解。冲量法和投影 Gauss–Seidel 不在允许范围内。
- **碰撞**：基于 SDF。可以用 Newton 1.8.0 的几何工具，不能调用 Newton 的求解器和 `CollisionPipeline`。
- **物理要求**：
  - 穿透不超过 0.5 mm；
  - 接触势能只在距离 2 mm 以内不为零；
  - 接触无回弹；
  - 库仑摩擦；
  - static 物体不动。
- **接口**：`Solver(scene, device)`、`step(dt)`、`state()`、`potential(pos, quat)`。
  - `state()` 报告质心位姿、速度、接触力和力矩、成对接触力，以及 `converged`（这一步是否收敛）和 `solve_error`（返回位姿到这一步势能精确极小点的距离上界）。
  - `potential()` 返回这一步的增量势能、梯度和 Hessian。
- **适用范围**：
  - dt 1/240–1/30 s，μ 0–1；
  - 速度不超过 30 m/s，时长不超过 6 s；
  - 不超过 12 个刚体，尺寸 3 mm–3.5 m；
  - 密度 100–20000 kg/m³，坐标分量不超过 5 km。

## 场景

- **公开场景**：3 个，在 [scenes/public](environment/scaffold/scenes/public)，分别是单盒落地、球滚下斜面、混合形状落地。
- **留出场景**：由种子生成，共 18 个场景、17 个族，生成器在 [tests/families.py](tests/families.py)。
  - 默认种子为 20261203。在 verifier 环境中设置 `S06_HOLDOUT_SEED` 就得到另一套场景，用于私有评测。

每个族对准一类已知的失败方式：

| 族 | 场景 | 考察 |
| --- | --- | --- |
| stack | 带偏航角的方块塔下落 | 棱上的梯度跳变；线搜索卡死 |
| landing ×2 | 倾斜的方块或棱柱以角、棱着地 | 角点和棱的采样 |
| table | 板放在静止桌面上 | 接触集合是否稳定 |
| terrain | 非凸 mesh 零件落在 mesh 地形上 | 离散 SDF 的精度和光滑性 |
| roll | 球或胶囊滚下斜面 | 滚动中的摩擦 |
| stick / slide | 摩擦角以下静止、以上滑动 | 静摩擦蠕动；动摩擦力的大小 |
| spin ×2 | 非对称惯量物体在空中翻滚 | 无力矩转动 |
| impact | 快速小球打薄板 | 不穿越 |
| far | 离原点 1–5 km 的慢滑块 | 远离原点时的精度 |
| rest240、coarse30、edge0、fastroll、bullet、heavythin | 适用范围的边缘 | 最小和最大步长下的静止和下落；μ = 0 时滑出凸棱；每步走过超过自身尺寸的滚动；20–30 m/s 打薄板；质量比数百、3 mm 薄板 |

## 提交与评分

collect 钩子把 /work/solver 下的全部 .py 收成 `/submission/source.json`。独立 verifier 先做源码审计，再把每个场景交给一个以 `solver` 用户运行的独立进程。verifier 和这个进程只通过管道交换 npz 帧，不用 pickle。评分全部由 verifier 从轨迹复算，agent 的自述不计分。

**硬门槛**：以下情况触发时，该场景记 0：
- 超时、崩溃、状态非有限；
- 初始状态与场景不符；
- 违反后向欧拉积分约定，容差 2e-6 m；
- static 物体移动；
- 违反变分约定：
  - 势能不有限；
  - 上报的接触力与势能梯度不一致；
  - 远离一切物体时仍有接触梯度；
  - 抬离地面后能量不一致；
  - `potential` 改变了求解器状态。

源码审计不过时，整份提交记 0。

**场景分**：穿透门槛 × 各规则质量的乘积 × 变分因子。
- 规则质量为 q = 1 / (1 + (误差/尺度)²)，有的规则带死区。
- 变分因子是每个场景 6–7 个探针步上软检查的通过比例：返回状态的 Newton 步长不超过 1e-6 m；verifier 自己的 Newton 能从扰动状态回到原状态。

| 规则 | 计算 | 尺度 |
| --- | --- | --- |
| 穿透门槛 | verifier 精确几何算出的最大穿透；穿过薄板直接记 0 | 1 mm，死区 0.5 mm |
| 能量 | 动能加势能不得增长 | 0.01，死区为重量 × 1 mm |
| 静止、落定高度、stick | 指定时刻之后的最大点速度；末态质心高度；静摩擦物体的漂移 | 10 mm/s；2 mm（死区 1 mm）；1 mm |
| line / roll | 暂态之后对匀加速的拟合残差，形式为后向欧拉解 | 1 mm |
| free spin | 角动量漂移；与精确积分的刚体转动之间的转角差 | 1%，0.02 rad |
| UQ | `solve_error` 经 verifier 自己找极小点核实的探针比例（实测 ≤ 2 × 声称 + 1e-8 m，声称 ≤ 100 × 实测 + 1e-5 m） | 比例 |
| 确定性 | stack、terrain、mixed-drop 在新进程中重跑后的最大差 | 1e-5 m |
| 收敛阶 | roll、spin、ball-ramp 用 dt/2、dt/4 重跑的观测阶，要求不低于 0.8 | 0.3 |

**总分**：(G − 0.05) / 0.95。G 是各族平均场景分的几何平均，每族下限 0.05；公开场景算一个族。`verifier/score.json` 另外报告 corner 子分，即范围边缘各族的平均。

每个 trial 的 `verifier/score.json` 记录源码摘要、留出种子、逐场景的原始指标、规则质量、探针结果和奖励，`verifier/*.npz` 保存回放轨迹。本地复算可用 [scripts/verify-s06-local.py](../../scripts/verify-s06-local.py)：它使用相同的场景、探针和规则，但不做进程隔离和源码审计。

## 已知限制

- **起步弹起不计分**：barrier 作用范围伸到正间隙时，放在接触处的物体可能被弹起。这是题面允许的建模选择，不计分。
- **留出场景没有密网格**：verifier 的精确穿透计算在约 3000 个三角形的网格上要十几分钟，所以留出场景不含密网格。
- **verifier 偏慢**：大部分时间花在重跑和范围边缘的场景上。
