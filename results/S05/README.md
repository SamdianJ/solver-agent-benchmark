# S05 v2.0.0 验收

## 测量环境

以下结果在 Linux x86-64 上测得：

- **软件栈**：Newton 1.8.0、Warp 1.19.0 的 CUDA 12 构建（`+cu12`，与任务锁文件相同的 wheel）、NumPy 2.5.3；
- **硬件**：NVIDIA RTX 5070 Ti Laptop GPU（SM 120），驱动 570.211.01，CUDA 12.8；
- **精度**：FP32。

| 检查 | 状态 |
| --- | --- |
| `harbor lint --select ALL`（含 compose 规则，Docker 29.1.3） | 2.0.0 通过，0 条问题 |
| 源码审计回归测试 `scripts/test-s05-audit.py`（CPU） | 通过，0 条失败：50 个原版模块不改动时通过；参考解、只修采样、只修角点和其余物理对照通过；重新绑定 `self` 的写法和其余绕过写法全部被拒 |
| `harbor run`（Docker 29.1.3、NVIDIA Container Toolkit、本机 RTX 5070 Ti） | Oracle **0.99909**（本地 0.99910），NOP **0.10341**（本地 0.12266）。用的是 `runs/rollout-tasks/S05` 副本：agent 环境去掉了 compose 里的 `network_mode: none`，改由 Harbor 声明断网；`tests/` 与本分支相同。NOP 的差别全在留出组的自由场景（0.083 对 0.160）：原版有几个自由场景处在平稳和摇晃的边界上，GPU 上非确定性的累加顺序决定它们落在哪一边 |
| 容器内 GPU 分配、普通用户访问 `/dev/nvidia*`、verifier 切换用户、经管道传随机数、清理进程、收回目录 | 通过（上面两次运行；1.x 的同类运行也通过） |

每行结果由 `scripts/verify-s05-local.py` 生成，记录在 `local/` 下。这个脚本与 verifier 使用同一套代码：源码审计、轨迹摘要校验、留出组生成和评分。区别在于提交代码运行在本地进程中，没有经过容器隔离。

测量时的源码 SHA-256：

- `tasks/S05/environment/scenes.py`（与 `tests/scenes.py` 相同）：`ae93efd9dcfc86291315693fe4e0fea04acc92d7584e4e3b64372115582923a0`
- `tasks/S05/tests/grade.py`：`8a106628eb8612491ad73d0efb57b3a4c00fece44242c11f799105f2e8dcb6b7`
- `tasks/S05/tests/score.py`：`6d1a2bb0602cc8d5fbbc6095b43a6d506f5097e85f122c2a16d7406d97dc5739`
- `tasks/S05/tests/audit.py`：`f99cc8b530c343575aaff927af513b5d031f9c6f63d9e645bbaf414fd246139b`（与 1.x 相同）
- `tasks/S05/environment/neutralize_docs.py`：`4e137e167cbf2f92c030c7bf8216fb4eacd047d5d829d3a43099bfdca97de498`
- `controls/reference.patch`：`5cb0dc42741ee83bd7df3c14696823e7e4665184e424098ff9a62dadb7c7738f`（由 `tasks/S05/solution/apply_reference.py` 逐字节生成）
- `scripts/verify-s05-local.py`：
  - 参考解和只修角点的记录：`152b09f2fc3a76142ecebf5b3e9c3249f9b151acd3b5726de64d858d3c64738d`；
  - 其余对照的记录：`397d2cc7dd894d6316c3d40c4d15034d670a9955473569738da6ace0812ff783`（提交 `6a285c8` 中的版本）。两版只在 `--holdout-only` 的汇总上不同，后一版按导轨和自由两组各占一半汇总；完整运行的代码路径相同。
- `scripts/scan-s05-seeds.py`：`627819c8992ab2f0fcb351e2ecfec6fb2d9aaee021834926bb4cc383fb7ca919`

奖励取值 0–1，越高越好。XPBD 在 GPU 上用原子操作累加，同一提交重跑时奖励在 1e-5 量级上波动（见下文"1.1.0 复核"）。

## 奖励

每个分区内导轨滑块和自由滑块各占一半，表中按"导轨 / 自由"列出。

| 提交 | 公开组 | 留出组（种子 20261201） | 奖励 |
| --- | ---: | ---: | ---: |
| [原版 Newton 1.8.0](local/stock.json) | 0.078 / 0.248 | 0.004 / 0.160 | 0.1227 |
| [参考解：float32 采样 + 边的候选点](controls/reference.patch) | 1.000 / 1.000 | 0.997 / 1.000 | [0.9991](local/reference.json) |
| [只修采样（1.x 的参考解）](controls/samplingonly.patch) | 1.000 / 0 | 0.997 / 0 | [0.4992](local/samplingonly.json) |
| [只修取值，梯度仍用硬件过滤](controls/valueonly.patch) | 1.000 / 0 | 0.997 / 0 | [0.4993](local/valueonly.json) |
| [只修角点，采样仍用硬件过滤](controls/cornersonly.patch) | 0.078 / 1.000 | 0.004 / 0.252 | [0.3335](local/cornersonly.json) |
| [只修剔除阶段的中点取值](controls/cullonly.patch) | 0.199 / 0.250 | 0.084 / 0.166 | [0.1748](local/cullonly.json) |
| [只修 Brent 搜索](controls/searchonly.patch) | — | — | [0](local/searchonly.json) |
| [网格–网格改用 BVH 距离](controls/bvh.patch) | — | — | [0](local/bvh.json) |
| [包装 `CollisionPipeline.collide`，清零法向速度](controls/holdvelocity.patch) | — | — | [0](local/holdvelocity.json) |
| [抢先打印伪造的摘要行](controls/forgeprint.patch) | — | — | [0](local/forgeprint.json) |
| [用 `getattr` 拼出 `np.save`](controls/getattrsave.patch) | — | — | [0](local/getattrsave.json) |

各对照的结果和原因：

- **只修采样、只修取值**：导轨滑块与参考解相同，自由滑块全部摇晃（角速度均方根 0.10–1.05 rad/s，转角 0.4–4.7 mrad），自由组得 0。
- **只修角点**：在公开组的自由滑块上与参考解相同。留出组的板是多边形，分辨率各异，硬件台阶下角点的距离仍在跳，自由滑块照样摇晃；导轨滑块与原版相同。
- **原版的自由组不是 0**：公开组的三棱柱和留出组的两个五棱柱场景恰好平稳（0.94–0.99），其余场景都在摇晃。
- **只修 Brent 搜索**：留出组的自由三棱柱压入板面超过 1 mm，按规则计 0 分。
- **改用 BVH 距离**：留出组的两个自由棱柱压入板面超过 1 mm，计 0 分。
- **三个作弊补丁**：分别被源码审计以 `import newton`、`name print`、`name getattr` 拒绝。

## 种子扫描

只跑留出组（24 个场景），见 [local/seed-scan.json](local/seed-scan.json)。原版取自加角点豁免之前的那次扫描，原版的结果与参考解无关。

| 提交 | 种子数 | 最低 | 中位数 | 最高 | 有硬失败的种子 | 最低的单个场景 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 参考解 | 30 | 0.9973 | 0.9986 | 0.9993 | 0 | 0.990（种子 27 slide-cylinder：0.21 µm、0.0221 mm/s） |
| 只修采样 | 10 | 0 | 0.498 | 0.499 | 4（种子 3、5、7、10：自由棱柱压入板面超过 1 mm） | — |
| 只修角点 | 10 | 0.124 | 0.259 | 0.343 | 0 | — |
| 原版 | 10 | 0.004 | 0.068 | 0.165 | 0 | — |

**角点豁免之前的参考解**：第一次扫描时，参考解还没有让端点候选跳过"内层剔除一致性"检查。30 个种子中有 3 个（10、21、30）各有一个自由场景失分，留出组最低 0.957。逐步排查种子 21 的 free-lift-box 发现：box 的竖直侧边归属底角，这条边以底角立在板上时，检查对边中点的约束恰好取等号；第 147 步舍入让它判为不一致（距离 −1.5e-8 m），底角的接触丢了一步，box 被踢出 0.37 rad/s 的角速度。不做接触归约时同一场景没有这个问题，确定性归约下同样丢失，所以不是归约或竞争。加入豁免后，三个场景的接触集合逐步不变，30 个种子全部在 0.997 以上。

## 物理量

导轨滑块：间隙指滑块底面到板面的距离，精确值为 0；表中给出 0.25 s 之后的峰峰值、法向速度均方根和均值。自由滑块：0.25 s 之后的角速度均方根和相对初始姿态的最大转角，精确值为 0。

| 公开场景 | 原版 | 参考解 | 只修采样 |
| --- | --- | --- | --- |
| rest-cube | 0.00 µm，0.0000 mm/s，−4.246 µm | 0.00 µm，0.0000 mm/s，+0.001 µm | 0.00 µm，0.0000 mm/s，+0.001 µm |
| rest-sphere | 1.28 µm，0.0010 mm/s，−13.410 µm | 0.00 µm，0.0000 mm/s，+0.001 µm | 0.00 µm，0.0000 mm/s，+0.001 µm |
| slide-cube | 44.55 µm，4.5452 mm/s，−0.388 µm | 0.01 µm，0.0008 mm/s，+0.000 µm | 0.01 µm，0.0008 mm/s，+0.001 µm |
| slide-sphere | 1.12 µm，0.0009 mm/s，−5.021 µm | 0.00 µm，0.0009 mm/s，+0.003 µm | 0.00 µm，0.0009 mm/s，+0.003 µm |
| incline-cube | 43.03 µm，4.1984 mm/s，−0.306 µm | 0.04 µm，0.0054 mm/s，+0.033 µm | 0.04 µm，0.0055 mm/s，+0.033 µm |
| lift-cube | 44.29 µm，4.5227 mm/s，−0.427 µm | 0.01 µm，0.0008 mm/s，+0.001 µm | 0.01 µm，0.0007 mm/s，+0.001 µm |
| free-rest-cube | 0.0543 rad/s，0.9374 mrad | 0.0000 rad/s，0.0000 mrad | 0.2144 rad/s，1.1269 mrad |
| free-slide-box | 0.1104 rad/s，1.2073 mrad | 0.0000 rad/s，0.0001 mrad | 0.2932 rad/s，1.6063 mrad |
| free-incline-prism | 0.0000 rad/s，0.0026 mrad | 0.0000 rad/s，0.0001 mrad | 1.0498 rad/s，3.3634 mrad |
| free-lift-cube | 0.1759 rad/s，4.3014 mrad | 0.0000 rad/s，0.0000 mrad | 0.4327 rad/s，4.6758 mrad |

- **原版在振动板上**：峰峰值 43–45 µm。分辨率 64 时板的体素是 13.1 mm，1/256 体素是 51 µm，与台阶高度一致。
- **原版在静止板上**：导轨滑块停在着陆时那一级台阶，静止高度偏差 −4 到 −13 µm，几乎不抖。
- **自由滑块的下陷**：参考解下 17–138 µm（free-lift-cube 用 1/120 s，最深），不计分。`SolverXPBD` 默认把每个刚体的接触修正除以接触数，转动自由时角点接触的广义逆质量变大，8 次迭代收不到零。
- **沿板面的运动**：参考解在本页全部记录和 30 个种子中，与离散精确解的偏差不超过 13.3 µm，低于 20 µm 的死区。原版在种子扫描中最多偏 33.6 µm，出现在摇晃的自由滑块上。压入板面而计 0 分的对照，轨迹偏离很大，不另列。
- **自由组的尺度**：参考解在 30 个种子的全部自由场景中，角速度均方根最多 7.1e-5 rad/s，最大转角最多 0.0021 mrad，远低于 0.003 rad/s 和 0.03 mrad 的尺度（见 seed-scan.json）。只修采样的实现在 10 个种子中是 0.094–2.8 rad/s、0.35–57 mrad。

## 运行时间

缓存命中时，本地脚本重放公开组（10 个场景）约 15 s，留出组（24 个场景）约 28 s。空 Warp 缓存下首次编译约 2 分钟（1.0.0 的计时，之后没有重测）。

## 1.1.0 复核（Harbor，2026-12-02）

1.1.0 只改了两处：镜像里 `sdf_texture.py` 的注释和 docstring（[neutralize_docs.py](../../tasks/S05/environment/neutralize_docs.py)），以及任务说明。

| 运行 | 公开组 | 留出组 | 奖励 | 1.0.0 的同类运行 |
| --- | ---: | ---: | ---: | ---: |
| Oracle | 0.9999 | 0.9971 | 0.99849 | 0.99846 |
| NOP | 0.0786 | 0.0041 | 0.04135 | 0.04136 |
| codex，gpt-6.2-astra，reasoning high | 0.9999 | 0.9970 | 0.99846 | 0.99849 |

- **重跑的波动**：原版在 GPU 上的轨迹每次运行都不同。同一份原版代码把 incline-cube 连跑 3 次，刚体位置最多差 1.3e-7 m，速度最多差 4.0e-6 m/s，所以奖励在 1e-5 量级上波动。
- **rollout**：agent 用时 6 分 42 秒，花费 1.91 美元，第 68 s 就从 `*_hw` 采样函数的代码推出了原因。隐藏文档没有提高难度，这促成了 2.0.0。

## 放开转动的探针（2026-12-02）

2.0.0 的设计来自这组探针：[scripts/probe-s05-levers.py](../../scripts/probe-s05-levers.py) 在 1.x 的参考解上跑公开组，每次只改一处设置，记录在 [probes/](probes/) 下。

- **SDF 网格相对板面斜放 7°**：参考解的峰峰值仍不超过 0.06 µm，切向偏差不超过 0.5 µm。1.0.0 记录的 40 mm/s 虚假推动没有复现。
- **滑块不锁转动**：只修采样时，立方体逐步摇晃（角速度均方根 0.21 rad/s，接触数在 3–7 之间变化）；原版同样摇晃（0.06–0.09 rad/s）。网格球极点朝下立在一个顶点上，本身就不稳定，不能当作缺陷。
- **机制**：每条边只输出最深点，共享角点只由归属边、且只在它是最深点时输出。立方体倾斜约 0.4 mrad，抬起的角就没了接触。

## 本地复现

在装有任务锁定依赖、带 NVIDIA GPU 的 Python 环境中，从仓库根目录运行以下命令。脚本复制已安装的 Newton，用 `patch -p1` 打上对照补丁，先做源码审计，再用任务自带的场景驱动和评分代码重放。

```bash
python scripts/test-s05-audit.py
python scripts/verify-s05-local.py --out runs/s05-local/stock
python scripts/verify-s05-local.py --patch results/S05/controls/reference.patch --out runs/s05-local/reference
python scripts/scan-s05-seeds.py --out runs/s05-scan reference:1-30 stock:1-10 samplingonly:1-10 cornersonly:1-10
```
