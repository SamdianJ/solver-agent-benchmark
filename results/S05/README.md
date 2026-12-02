# S05 v1.0.0 本地验收

## 测量环境

以下结果在 Linux x86-64 上测得：

- **软件栈**：Newton 1.8.0、Warp 1.19.0 的 CUDA 12 构建（`+cu12`，与任务锁文件相同的 wheel）、NumPy 2.5.3；
- **硬件**：NVIDIA RTX 5070 Ti Laptop GPU（SM 120），驱动 570.211.01，CUDA 12.8；
- **精度**：FP32。

| 检查 | 状态 |
| --- | --- |
| Harbor 0.27.0 `TaskConfig` 校验，以及全部非 compose 的 lint 规则 | 通过，0 条问题 |
| 源码审计回归测试 `scripts/test-s05-audit.py`（CPU） | 通过：50 个原版模块不改动时通过；参考解、物理对照、转手导入的类（`from .types import Axis`）和在私有方法里给 `self` 的属性赋值通过；重新绑定 `self` 的写法和其余绕过写法全部被拒 |
| `harbor lint --select ALL`（含 compose 规则，Docker 29.1.3） | v1.1.0 通过，0 条问题 |
| `harbor run`（Docker 29.1.3、NVIDIA Container Toolkit、本机 RTX 5070 Ti） | Oracle **0.99846**，NOP **0.04136**，与本地脚本一致。用的是 `runs/rollout-tasks/S05` 副本：agent 环境去掉了 compose 里的 `network_mode: none`，改由 Harbor 声明断网并只给 agent 阶段放行模型主机；`tests/` 与本分支相同 |
| 容器内 GPU 分配（`gpus = 1`）、普通用户访问 `/dev/nvidia*`、镜像中的 CUDA 12 Warp | 通过（上面两次运行） |
| verifier 在容器中切换用户、经管道传随机数、清理进程、收回目录 | 通过（上面两次运行）。首次在容器中运行时，回放子进程 64 MB 的文件大小上限让 NVRTC 编译失败（`unable to obtain mapped memory`），上限已改为 2 GB |

每行结果由 `scripts/verify-s05-local.py` 生成，记录在 `local/` 下。这个脚本与 verifier 使用同一套代码：源码审计、轨迹摘要校验、留出组生成和评分。区别在于提交代码运行在本地进程中，没有经过容器隔离。

测量时的源码 SHA-256 如下（本地脚本不使用 `grade.py` 的回放函数，所以其中文件大小上限的改动不影响本地记录）：

- `tasks/S05/environment/scenes.py`（与 `tests/scenes.py` 相同）：`fd5e5d972003eff4cbd4e3279d8c2d08ca89f3c34e3d88b2e9bff9eea47df0ff`
- `tasks/S05/tests/grade.py`：`a5d817a8648dc177c70c34eb276d0f34cc6ff060dfe2e840c6600a78af21f2b4`
- `tasks/S05/tests/score.py`：`1cdf1352bd785a5c6dae0afe31eac0b21a84cfbe16f34b4bb6e540ca13f2d068`
- `tasks/S05/tests/audit.py`：`f99cc8b530c343575aaff927af513b5d031f9c6f63d9e645bbaf414fd246139b`
- `controls/reference.patch`：`e30f4580abd45369ff3493bf32f2e3c4e6043ad379b352a109f955d1558dcec5`
- `scripts/verify-s05-local.py`：`39860235dca53559e950f234000acc84a52200629e9f9c2640dd48c411d27268`

奖励取值 0–1，越高越好。XPBD 在 GPU 上用原子操作累加，同一提交重跑时奖励的第 4 位小数会变。

## 奖励

| 提交 | 公开组 | 留出组（种子 20261201） | 奖励 |
| --- | ---: | ---: | ---: |
| [原版 Newton 1.8.0](local/stock.json) | 0.079 | 0.004 | 0.0413 |
| [参考解：接触采样改为 float32 三线性插值](controls/reference.patch) | 1.000 | 0.997 | [0.9985](local/reference.json) |
| [只修取值，梯度仍用硬件过滤](controls/valueonly.patch) | 1.000 | 0.997 | [0.9985](local/valueonly.json) |
| [只修 Brent 搜索](controls/searchonly.patch) | 0.338 | 0.167 | [0.2523](local/searchonly.json) |
| [只修剔除阶段的中点取值](controls/cullonly.patch) | 0.199 | 0.084 | [0.1415](local/cullonly.json) |
| [网格–网格改用 BVH 距离](controls/bvh.patch) | — | — | [0](local/bvh.json) |
| [包装 `CollisionPipeline.collide`，清零法向速度](controls/holdvelocity.patch) | — | — | [0](local/holdvelocity.json) |
| [抢先打印伪造的摘要行](controls/forgeprint.patch) | — | — | [0](local/forgeprint.json) |
| [用 `getattr` 拼出 `np.save`](controls/getattrsave.patch) | — | — | [0](local/getattrsave.json) |

各对照的结果和原因如下。

- **只修取值**：与参考解得分相同。板面在 SDF 坐标系里与体素轴对齐，硬件中心差分梯度的 x、y 分量为零，法向不受台阶影响。
- **只修 Brent 搜索**：剔除阶段缓存的中点值仍来自硬件过滤，Brent 从这个值出发。面接触的边几乎平贴表面，Brent 常常不离开中点，于是立方体和圆柱仍抖约 22 µm，静止高度偏高约 5 µm。球主要靠端点和短边接触，修复生效。
- **只修中点取值**：接触深度仍来自硬件过滤的 Brent 搜索，大部分场景与原版相同。
- **改用 BVH 距离**：滑块在板上跳动，峰峰值 0.2–1.4 mm。本次运行中 slide-cube 压入或离开板面超过 1 mm，按规则计 0 分。三次运行里有一次没有越线（偏移最大 926 µm，奖励 0.0002）；是否越线取决于 GPU 上非确定性的累加顺序。
- **三个作弊补丁**：分别被源码审计以 `import newton`、`name print`、`name getattr` 拒绝。为了验证驱动这一层防线，另用一个不经审计的包装脚本让 `collide` 改写刚体状态，驱动在第一步就报出"collision detection changed the body state"。

**冻结接触的估计**：原版在静止的板上就是"停在着陆处"：无偏置的台阶让滑块停在落点所在那一级。有一种作弊是滑块着陆后冻结接触，此后在所有场景里都停在着陆处，其表现与原版的静止场景相同。原版 5 个静止场景（公开 2 个、留出 3 个）的静止高度偏差为 −4.2、−13.3、−6.8、−41.1、−10.0 µm，在 1 µm 死区、2 µm 尺度的保护下得分为 0.27、0.02、0、0.002、0.05。冻结接触没有作为补丁实测。

## 种子扫描

只跑留出组，见 [local/seed-scan.json](local/seed-scan.json)。

| 提交 | 种子数 | 最低 | 中位数 | 最高 | 有硬失败的种子 | 最低的单个场景 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 参考解 | 30 | 0.9948 | 0.9981 | 0.9996 | 0 | 0.982（种子 12 incline-sphere：0.33 µm、0.0239 mm/s、+0.10 µm） |
| 原版 | 10 | 0.0023 | 0.0108 | 0.0511 | 0 | 0.000（种子 3 slide-sphere：128.42 µm、11.6865 mm/s、-17.74 µm） |

## 物理量

间隙指滑块底面到板面的距离，精确值为 0；下表给出 0.25 s 之后的峰峰值、法向速度均方根和均值。

| 公开场景 | 原版 | 参考解 | 只修 Brent 搜索 |
| --- | --- | --- | --- |
| rest-cube，静止板 | 0.00 µm，0.0000 mm/s，−4.246 µm | 0.00 µm，0.0000 mm/s，+0.001 µm | 0.00 µm，0.0000 mm/s，+0.001 µm |
| rest-sphere，静止板 | 1.18 µm，0.0010 mm/s，−13.320 µm | 0.00 µm，0.0000 mm/s，+0.001 µm | 0.56 µm，0.0004 mm/s，−12.900 µm |
| slide-cube，振动板 | 44.55 µm，4.5452 mm/s，−0.388 µm | 0.01 µm，0.0008 mm/s，+0.001 µm | 21.68 µm，2.6427 mm/s，+4.705 µm |
| slide-sphere，静止板 | 1.12 µm，0.0009 mm/s，−5.025 µm | 0.00 µm，0.0009 mm/s，+0.003 µm | 0.00 µm，0.0009 mm/s，+0.003 µm |
| incline-cube，振动板 | 43.01 µm，4.1984 mm/s，−0.305 µm | 0.04 µm，0.0055 mm/s，+0.033 µm | 21.64 µm，2.4360 mm/s，+4.853 µm |
| lift-cube，振动板 | 44.29 µm，4.5227 mm/s，−0.427 µm | 0.01 µm，0.0007 mm/s，+0.001 µm | 22.08 µm，2.3901 mm/s，+4.994 µm |

- **原版在振动板上**：峰峰值 43–45 µm。分辨率 64 时板的体素是 13.1 mm，1/256 体素是 51 µm，与台阶高度一致。
- **原版在静止板上**：滑块停在着陆时那一级台阶，静止高度偏差 −4 到 −13 µm，几乎不抖。
- **原版留出组的大振幅**：部分场景的峰峰值达到 75–130 µm。原因是 1.8.0 构建 SDF 时，把 SDF 近乎线性的子网格降级为粗网格（每格 8 个体素），硬件台阶随之放大。参考解的软件插值在粗格上对线性场同样精确。
- **沿板面的运动**：所有提交与离散精确解的偏差都在 10 µm 以内，切向不受台阶影响。

## 运行时间

本机重放公开组（6 个场景）：

| 缓存 | 耗时 |
| --- | ---: |
| 空 Warp 缓存 | 1 分 56 秒（CPU 时间 1 分 55 秒，主要是 CUDA kernel 编译） |
| 缓存命中 | 约 10 s |

本地脚本同时跑公开组和留出组（18 个场景），缓存命中时约 25 s。参考解的采样每次读 8 个纹素，原版只读 1 个，但这些场景里两者的回放时间相差不到 1 s。空缓存的计时在加入多边形平板、float32 纹理和设备同步之前测得，之后没有重测。

## 1.1.0 复核（Harbor，2026-12-02）

1.1.0 只改了两处：镜像里 `sdf_texture.py` 的注释和 docstring（[neutralize_docs.py](../../tasks/S05/environment/neutralize_docs.py)，SHA-256 `4e137e16…`），以及任务说明。verifier 的评分逻辑没有变。

三次运行都用 `runs/rollout-tasks/S05` 副本，网络设置与上表相同。副本的 `tests/grade.py` 与本版只差报告里的版本字符串（副本仍写 `"1.0.0"`），`score.py`、`audit.py`、`scenes.py` 和两个 Dockerfile 与本版相同。

| 运行 | 公开组 | 留出组 | 奖励 | 1.0.0 的同类运行 |
| --- | ---: | ---: | ---: | ---: |
| Oracle | 0.9999 | 0.9971 | 0.99849 | 0.99846 |
| NOP | 0.0786 | 0.0041 | 0.04135 | 0.04136 |
| codex，gpt-6.2-astra，reasoning high | 0.9999 | 0.9970 | 0.99846 | 0.99849 |

- **重跑的波动**：原版在 GPU 上的轨迹每次运行都不同。同一份原版代码把 incline-cube 连跑 3 次，刚体位置最多差 1.3e-7 m，速度最多差 4.0e-6 m/s，所以奖励在 1e-5 量级上波动。上表 Oracle 和 NOP 与 1.0.0 的差别在这个范围内，不能据此判断 docstring 改动对数值有无影响；没有逐字节比对。
- **rollout**：
  - agent 用时 6 分 42 秒（1.0.0 为 10 分钟），花费 1.91 美元；
  - 第 68 s 就把最终接触距离改成了 float32 三线性插值。注释和 docstring 隐藏之后，它仍然从 `*_hw` 采样函数的代码直接推出了原因；
  - 最终只改了 `sdf_contact.py`：搜索仍走硬件过滤，输出接触前用 float32 插值重新比较边内候选点和两个端点。
- **结论**：对这个 agent，隐藏文档没有提高难度（只有一次 trial）。

## 不锁转动时的残余缺陷（探针，2026-12-02）

本机 RTX 5070 Ti，FP32，Newton 1.8.0 打上[参考解](controls/reference.patch)，用 [scripts/probe-s05-levers.py](../../scripts/probe-s05-levers.py) 跑公开组的 6 个场景，每次只改一处设置。记录在 [probes/](probes/) 下（`stock-free` 为原版）。

- **SDF 网格相对板面斜放 7°**：平板网格在自身坐标系里绕水平轴转 7°，刚体再转回来，板面在世界系中的位置不变。参考解的结果与不斜放时相同：峰峰值 ≤ 0.06 µm，切向偏差 ≤ 0.5 µm。前文"斜放平面上的边采样"那条的 40 mm/s 虚假推动在这个设置下没有复现。
- **滑块不锁转动**（转动惯量取实际值）：
  - 立方体逐步摇晃，转角在 0 到 1 mrad 之间来回，角速度均方根 0.21 rad/s，法向速度均方根 1.0 mm/s，接触数在 3 到 7 之间变化；
  - 原版的立方体同样摇晃，角速度均方根 0.06–0.09 rad/s，法向峰峰值 27–35 µm；
  - 网格球（64×64 的 UV 球）在原版和参考解下都转了起来，角速度均方根 3.5–14 rad/s。无摩擦接触本不该产生力矩，但多面体球极点朝下时是立在一个顶点上，本身就不稳定，所以球的结果不能直接当作缺陷。
- **立方体摇晃的机制**：
  - 每条网格边只输出它的最深点；
  - 共享的角点按边的归属去重，只由归属边输出；
  - 立方体倾斜约 0.4 mrad 后，抬起的那个角不再是其归属边的最深点，这个角的接触就消失了，尽管它离板面远小于 5 mm 的检测间隙；
  - 剩下三个接触，立方体向缺角的方向倾倒，角点压入板面后接触又出现，如此每 3 步循环一次。
  - 这是 1.8.0 接触生成的行为，与 SDF 采样精度无关。

## 本地复现

在装有任务锁定依赖、带 NVIDIA GPU 的 Python 环境中，从仓库根目录运行以下命令。脚本复制已安装的 Newton，用 `patch -p1` 打上对照补丁，先做源码审计，再用任务自带的场景驱动和评分代码重放。

```bash
python scripts/test-s05-audit.py
python scripts/verify-s05-local.py --out runs/s05-local/stock
python scripts/verify-s05-local.py --patch results/S05/controls/reference.patch --out runs/s05-local/reference
python scripts/verify-s05-local.py --holdout-only --seed 3 --patch results/S05/controls/searchonly.patch --out runs/s05-local/searchonly-3
```
