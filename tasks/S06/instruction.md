在 /work/solver 中实现一个刚体动力学求解器。

## 方法

用增量势能（能量变分）的隐式时间积分：每一步求

x_{n+1} = argmin_x E(x)，E = 惯性项 + 重力势能 + 接触势能 + 摩擦耗散势，

并用 Newton 法（或其变体）求这个极小值。每步返回的状态必须是这一步 E 的极小点。速度层的冲量法、投影 Gauss–Seidel 之类不是这里要的方法。

## 要求

- **形状**：box、ball、capsule、prism、mesh。形状的定义、场景格式和单位见 /opt/s06/scene.py。mesh 是闭合的三角网格，可以非凸，质心不一定在原点。
- **碰撞**：检测和接触距离一律基于有符号距离场（SDF）。解析形状用解析 SDF，mesh 用离散 SDF。
  - 可以调用 Newton 1.8.0 的几何工具，例如 `newton.Mesh`、`Mesh.build_sdf` 和 `newton.geometry` 中的 SDF 函数。
  - 不能调用 Newton 的求解器（`newton.solvers`）和 `CollisionPipeline`。
  - 提交的源码会被扫描，用到这些名字、或用 `exec`、`eval`、`__import__`、`importlib` 的，整份提交记 0 分。
- **物理**：
  - 重力；
  - 刚体之间、刚体与地面之间不得穿透，允许不超过 0.5 mm 的数值穿透；
  - 接触势能只在两者距离小于 2 mm 时不为零；
  - 接触无回弹；
  - 库仑摩擦，系数取场景的 `mu`，静摩擦与动摩擦相同；
  - `static` 物体固定不动。
- **质量性质**：质量、质心和惯量由形状和密度算出，由你的求解器负责。

## 适用范围

公开场景和留出场景的参数都在下面的范围内，求解器在整个范围内都要正确：

- **时间步长** `dt`：1/240 – 1/30 s；
- **摩擦系数** `mu`：0 – 1；
- **速度**：质心速度不超过 30 m/s；
- **时长**：不超过 6 s；
- **刚体数**：不超过 12 个（含 static 物体）；
- **尺寸**：最小特征 3 mm（例如薄板的厚度），最大 3.5 m；
- **密度**：100 – 20000 kg/m³，相互接触的物体质量比可到 1000 倍；
- **位置**：每个坐标分量的绝对值不超过 5 km。

## 接口

/work/solver/solver.py 中的类 `Solver`。可以在 /work/solver 下新增模块；该目录以外的改动不会被收集。

```python
class Solver:
    def __init__(self, scene: Scene, device: str): ...   # device 为 "cuda:0"
    def step(self, dt: float) -> None: ...
    def state(self) -> dict[str, np.ndarray]: ...
    def potential(self, pos: np.ndarray, quat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]: ...
```

驱动先调用一次 `state()`（初始状态），然后每步依次调用 `step(dt)` 和 `state()`。`state()` 返回以下数组，N 为场景中的刚体数（含 static 物体），按场景中的顺序排列：

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `pos` | (N, 3) | 质心位置，世界系 [m] |
| `quat` | (N, 4) | 姿态四元数 (x, y, z, w)，把物体系的向量转到世界系；物体系就是场景中形状的坐标系 |
| `lin_vel` | (N, 3) | 质心速度，世界系 [m/s] |
| `ang_vel` | (N, 3) | 角速度，世界系 [rad/s] |
| `contact_force` | (N, 3) | 这一步里作用在该刚体上的接触合力（法向加摩擦），世界系 [N] |
| `contact_torque` | (N, 3) | 同一组接触力对质心的合力矩，世界系 [N·m] |
| `pair_force` | (N+1, N+1, 3) | `pair_force[i, j]` 是刚体 i 作用在刚体 j 上的接触力 [N]；下标 N 表示地面 |
| `converged` | () | bool：这一步的求解是否达到了你的收敛判据 |
| `solve_error` | () | 返回的位姿与这一步增量势能的精确极小点之间距离的上界 [m]；转动按转角 × 物体包围半径折算，取所有刚体的最大值 |

- **初始状态**：第一次 `state()` 返回场景的初始状态。场景给的是形状坐标系的位姿和质心速度，你要换算出质心位置。
- **积分约定**：每一步满足 `pos_{n+1} = pos_n + dt · lin_vel_{n+1}`（后向欧拉）。转动的更新方式不限。
- **求解状态**：没有收敛的步也可以返回，但 `converged` 和 `solve_error` 要如实。初始状态报 `converged = True`、`solve_error = 0`。

`potential(pos, quat)` 在任意给定的构形处，计算**刚完成的这一步**的增量势能 E：
- **输入**：`pos` 是 (N, 3) 的质心位置，`quat` 是 (N, 4) 的姿态，含义与 `state()` 相同。
- **E 的内容**：惯性、重力、接触和摩擦四项都要包含。摩擦如果用滞后量（例如上一次迭代的法向力和切平面），就用这一步实际用的那一组。
- **返回值**：均为 float64。
  - E 的值；
  - 梯度 (N, 6)；
  - Newton 法用的 Hessian (6N, 6N)：对称、半正定，可以是 Gauss–Newton 或投影后的近似。
- **自由度**：每个刚体 6 个，依次是质心平移的 3 个分量，以及左乘到姿态上的世界系转动向量的 3 个分量，即 R → exp([θ]×) R 在 θ = 0 处求导。static 刚体对应的行和列为 0。
- **不可行构形**：E 可以是 +inf，比如 barrier 的不可行区域。
- **调用约束**：`potential` 不得改变求解器的状态。
- **与上报接触力的关系**：上报的 `contact_force` 和 `contact_torque` 应当就是接触势能和摩擦势能对平动、转动自由度的负梯度。
- **verifier 的用法**：verifier 会在若干步之后调用 `potential`，检查三件事：
  - 返回的状态是这个势能的极小点；
  - E、梯度和 Hessian 彼此一致；
  - E 是一个真实的、只在接触时起作用的接触势能加上惯性势能。
- **`solve_error` 的核对**：verifier 在这些步上从返回的状态出发，用自己的 Newton 迭代找到这个势能的极小点，量出实际距离。要求实际距离不超过 `solve_error` 的 2 倍；`solve_error` 也不能超过实际距离的 100 倍（1e-5 m 以内都算足够紧）。

## 试跑

```bash
python /opt/s06/run_public.py --out /tmp/public                 # 公开示例场景
python /opt/s06/run_public.py --out /tmp/mine my_scene.json     # 你自己写的场景
```

每个场景的轨迹存为 npz。运行器不打分。公开示例场景在 /opt/s06/scenes/public。

## 评测

- **场景**：独立的 verifier 在干净的环境中装入 /work/solver，重放公开场景和一组留出场景。留出场景覆盖全部五种形状、多刚体堆叠、不同的时间步长、摩擦系数、初始位姿和速度。
- **运行方式**：每个场景在单独的进程中运行，限时 300 s（墙钟，含 kernel 编译）。部分场景会在新进程中再跑一遍，部分场景会改用 1/2 和 1/4 的时间步长再跑：同一场景重跑应得到同样的轨迹，时间步长减小时轨迹应收敛。
- **评分**：根据记录的轨迹，从物理正确性上连续评分，奖励为 0–1。
- **该场景计 0 分的情况**：
  - `potential` 缺失、报错，或与求解结果不一致；
  - 超时、进程崩溃；
  - 状态非有限；
  - 初始状态与场景不符；
  - 违反积分约定；
  - static 物体移动。

预算 120 分钟、4 CPU、16 GiB 内存、1 块 NVIDIA GPU，运行时断网。可用 NumPy、Warp 1.19 和 Newton 1.8.0，没有 SciPy。
