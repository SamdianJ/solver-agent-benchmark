# S01 接触摩擦基线

使用 Newton 1.8.0 的 `newton.solvers.SolverSemiImplicit` 测量斜面静置漂移和水平滑块停止距离。Harbor 运行 NOP，随后以普通用户运行公开场景，在独立容器中根据质心轨迹重算指标。reward 为 1 表示原版内核及轨迹校验通过。

[低速摩擦参考解及同条件对照](../../references/s01-contact-friction/README.md)提供了修改后的内核、复跑命令和两种步长下的差异。

## 水平推块加载、卸载和反向

使用同一个 1 kg 滑块与水平面。沉降 0.5 s 后，通过质心施加世界 x 方向的力。每个方向各运行一个 3.5 s 周期，先正向再反向，两个周期之间保留全部仿真状态。下表的力按理论库仑上限 Fc = μmg = 4.905 N 归一化，反向周期整体变号。

| 周期内时间 | 推力程序 |
| --- | --- |
| 0–0.5 s | 从零线性增至 0.5 Fc |
| 0.5–1.5 s | 保持 0.5 Fc，用质心沿推力方向的净位移测量恒载漂移 |
| 1.5–2.4 s | 从 0.5 Fc 线性增至 1.4 Fc，跨越理想静摩擦上限 |
| 2.4–2.5 s | 保持 1.4 Fc |
| 2.5–2.7 s | 线性卸载到零 |
| 2.7–3.5 s | 保持零载，测重新停住的时间和滑行距离 |

每个积分步施加该步中点的推力，记录步末质心位置、速度、瞬时指令力和该步施加的力。独立 verifier 逐步核对力和时间轴。起滑报告两个操作性指标：沿推力方向的速度首次达到 1 或 20 mm/s 并连续保持至少 20 ms 时的指令力。重新停住指平面速率降至 1 mm/s 及以下，连续保持到零载窗口末尾且不少于 100 ms。它的时间起点是外力完全归零时。

理想库仑滑块在半极限恒载时位移为零，在 4.905 N 处开始滑动。按本题的线性加载速率，理想轨迹达到 1 和 20 mm/s 时的力分别约为 5.004 N 和 5.348 N。卸载完毕后理论上再过 60 ms 停止。这些参照采用相同的静、动摩擦系数和纯平移假设。

在项目根目录执行 `wsl.exe -d Ubuntu -- bash scripts/s01-push.sh`，依次运行原版、仅调 kf=400 和四次曲线。每种都使用 0.50 和 0.25 ms 步长。运行目录中的 `push_comparison.csv` 和 `push_comparison.json` 汇总两种方向，后者还记录每个 trial 的指标路径。逐积分步轨迹位于各 trial 的 `artifacts/work/output/push.csv`。[场景](environment/push.py) · [指标实现](tests/measure_push.py)

首轮正向恒载 1 s 的漂移在原版约为 6.13 mm，四次曲线在两个步长下均约为 1.96 mm。仅调 kf 的结果随步长减半由 1.91 mm 降到 1.53 mm，其达到 1 mm/s 的推力也由 0.824 N 变为 1.593 N。所有方案在完全卸载后 65.0–67.5 ms 达到持续停止条件。原版速率首次降至阈值后即保持在阈值内，另外两种方案均各回升越过阈值一次，正反方向观测一致。[12 组正反向指标](../../results/S01/pilot/push_comparison.csv) · [推力与运动轨迹图](../../results/S01/pilot/push_response.png)

## 首轮结果

| 积分步长 | 斜面 2 s 漂移 | 平均下滑速度 | 水平停止距离 | 相对理想停距误差 |
| --- | ---: | ---: | ---: | ---: |
| 0.50 ms | 8.5186 mm | 4.2593 mm/s | 407.256 mm | −0.121% |
| 0.25 ms | 8.5188 mm | 4.2594 mm/s | 407.504 mm | −0.060% |

理想库仑停距为 407.747 mm，两种步长均在 0.410 s 的采样点首次满足持续停止判据。步长减半后，水平停距的绝对偏差从 0.492 mm 降至 0.243 mm，斜面仍保持近似恒速蠕滑。[逐项指标](../../results/S01/pilot/metrics.json) · [轨迹图](../../results/S01/pilot/s01-baseline.png)

## 测量条件

- 共用一块 1 kg、0.20 × 0.20 × 0.10 m 的长方体。平面和滑块使用相同材料，μ = 0.5，切向增益 kf = 100 N·s/m，法向刚度 ke = 50,000 N/m，法向阻尼 kd = 100 N·s/m，关闭黏附和额外角阻尼。重力加速度为 9.81 m/s²。
- 初始时滑块相对平面静止，法向间隙为 1 mm。先运行 0.5 s 让接触沉降，此后按 5 ms 间隔记录 2 s 的质心位置和线速度。
- 斜面倾角为 10°，低于理想临界角 atan(0.5) ≈ 26.57°。保持沉降后的状态，将观察窗内的质心位移投影到下坡方向。
- 水平面在沉降后施加 2 m/s 的初始水平速度，将其余速度分量清零。取平面速度降至 1 mm/s 及以下、持续到记录结束且至少保持 100 ms 的首个采样点，计算从给速点至该点的水平位移。理想参照为 v₀²/(2μg)。

## 复跑

在项目根目录的 PowerShell 中运行以下命令。每次都会创建独立结果目录，并检查 Harbor trial 状态及独立 verifier 产物。

```powershell
wsl.exe -d Ubuntu -- bash scripts/s01-baseline.sh
```

Agent 容器采用 2 个 CPU、2 GiB 内存和禁网配置。Python 基础镜像按 digest 固定，Newton 1.8.0、Warp 1.19.0 和 NumPy 2.5.3 的 Linux x86_64 wheel 由 SHA-256 锁定。可编辑的 Newton 源码位于容器内的 `/work/newton`。基线 verifier 核对接触内核与上游 v1.8.0 的内容哈希；参考解任务使用同一测量代码，并校验对应修改版的内核哈希。[上游 v1.8.0 接触内核](https://github.com/newton-physics/newton/blob/v1.8.0/newton/_src/solvers/semi_implicit/kernels_contact.py)

斜面静置与水平停距的场景实现在 [baseline.py](environment/baseline.py)，指标定义在 [measure.py](tests/measure.py)。每个 trial 在 `artifacts/work/output/` 保留原始 CSV、场景参数和仿真日志。原有两项场景的指标位于 `verifier/metrics.json`，双向推块指标位于 `verifier/push_metrics.json`。
