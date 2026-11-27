改进 Newton 1.8.0 的 SolverSemiImplicit 刚体接触摩擦。让亚临界荷载下的物块保持静止，载荷超过库仑极限后正确起滑，卸载后可靠复停，并保持自由滑块的解析停距。请实现对质量、摩擦系数、斜面角度和时间步变化都有效的接触更新。

可在 /work/newton/_src/solvers/semi_implicit 下修改或新增同级 Python 模块，如需适配共享内核，还可修改 featherstone/solver_featherstone.py。保留原有模块和公开构造接口。评测按标准方式创建 SolverSemiImplicit(model, angular_damping=0.0)，开启 latest 接触匹配。

在 CPU 沙箱中运行 python /opt/s01/scenes.py --out /tmp/public 可生成两个公开步长的三组 CSV。公开斜面为 10°，水平滑块初速 2 m/s；1 kg 物块的摩擦系数为 0.5。推块经历正反向加载、半极限恒载、超限和完全卸载。可用 --dt 0.0005 单独调试。预算为 60 分钟、2 CPU、2 GiB 内存，运行时断网。

提交时将改动保存在上述源文件。Harbor 会自动快照源码；独立 verifier 在干净的 Newton 环境中重放公开与留出参数并返回 0–1 连续奖励。各组均衡计入斜面保持、亚临界漂移、滑停距离、两档起滑速度和持续复停。非有限轨迹、严重穿透和越界导致零分；冻结物体或跳过起滑会限制总分。
