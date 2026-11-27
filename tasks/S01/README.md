# S01 · 接触摩擦稳定性

Harbor 0.27.0 的单步代码研发环境，版本 1.0.0，难度 L2。被评对象是修改求解器的 coding agent/harness。每个 episode 从固定 Newton 1.8.0 CPU 源码开始，agent 在沙箱中编辑和试跑，提交冻结后只发放一次终局奖励。

## 启动

安装 Docker Engine、Compose v2 及 Harbor 0.27.0。首次构建需要联网获取固定摘要的 Debian/Python 基础镜像和带哈希的二进制依赖。进入包含本目录的项目后运行以下命令。若使用独立下载包，解压后把路径改为 `S01`。

```bash
harbor lint --select ALL tasks/S01
harbor run --yes -p tasks/S01 -e docker -a nop --jobs-dir runs --job-name s01-stock
harbor run --yes -p tasks/S01 -e docker -a oracle --jobs-dir runs --job-name s01-reference
```

训练时将 `-a` 换成自己的 Harbor agent 适配器。Agent 限时 3600 s，agent 和 verifier 各使用 2 CPU、2048 MB，运行容器关闭网络。模型调用和 token 预算由 harness 管理。独立 verifier 总限时 600 s，单个参数组回放限时 240 s。容器首次构建和 Warp 首次 JIT 会增加耗时。

## 提交与评分

[任务说明](instruction.md)列出 agent 可修改的路径。collect 钩子将 solver 源码归档为 `/submission/source.json`，上限 2 MB。独立容器从相同锁定依赖开始安装提交，使用随题的场景驱动以普通用户重放物理。评分脚本读取新生成的逐步推块轨迹和 5 ms 采样的斜面、滑停轨迹。Agent 的自报分数和运行日志不参与计算。

| 评分项目 | 权重 | 衡量方式 |
| --- | ---: | --- |
| 斜面保持 | 25% | 沉降 0.5 s 后，2 s 内沿坡位移峰峰值 |
| 亚临界保持 | 20% | 正反向各保持半极限载荷 1 s 的位移峰峰值 |
| 水平自由滑停 | 20% | 持续停稳位置对解析停距的相对误差 |
| 起滑 | 20% | 两个方向达到 1 和 20 mm/s 并保持 20 ms 的推力，相对理想加载响应的误差 |
| 复停 | 15% | 卸载后速度最后一次降到 1 mm/s 并持续至少 100 ms 的时刻，与理想时刻的偏差 |

子分为 `1/(1+(误差/尺度)²)`。斜面和推块尺度各 0.5 mm，停距 2.5%，起滑力为库仑上限的 5%，复停为 20 ms。公开两个步长与两组留出工况分区，各占总分一半。任一工况无法完成自由滑停、停距超出理想值的 0.5–1.5 倍、任一方向未起滑或未复停，总分封顶 0.25。轨迹缺失、时间轴或载荷错误、穿透超过 5 mm、明显脱离平面、非有限状态和仿真进程失败均计 0 分。

默认校准种子为 20261127，使用 `S01_SEED=12345 harbor run ...` 可从 verifier 端生成另一组质量、摩擦系数、斜角和初速度。留出步长为 1/3000 s 与 0.20 ms。公开仓库可复现默认工况；用于私有评测时由运营方保管独立种子。项目提供研究用物理行为评测；本版覆盖单箱与单平面，未逐接触审计摩擦锥、堆叠及抓取，尚未验证对恶意 Python 提交的完备隔离。

每个 trial 的 `verifier/score.json` 包含源码摘要、版本、种子、场景参数、原始指标、分项和奖励。`reward.txt` 写入 Harbor 的 0–1 奖励，`verifier/*.csv.gz` 保存重放轨迹。源码、seed 和运行时版本可用于复现。默认公开参数下，旧基线在斜面漂移约 8.52 mm，在水平恒载下漂移约 6.13 mm。切向历史参考解使用逐点位移弹簧、摩擦锥投影与有限切向阻尼，以标准构造器默认启用。参见[评分实现](tests/score.py)和[参考解](solution/tangential.py)。
