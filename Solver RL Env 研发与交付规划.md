# Solver RL Env 研发与交付规划

> 版本：v0.1（2026-11-25）\
> 状态：Draft / 方案评审\
> 目标客户：需要高质量 coding-agent / LLM agent 训练与评测环境的客户\
> 核心对象：以物理仿真与数值求解器研发任务为载体，评估并训练 Solver Harness 在固定预算下的工程问题解决能力。

## 1. 项目定位与设计原则

### 1.1 项目目标

把 Solver 团队在物理建模、数值算法、GPU 求解器、仿真验证和工程调试中的专家经验，沉淀为可复现、可执行、可评分、可用于 RL 训练的 Harbor environments。每道题不是单纯的算法问答，而是一个受限的软件工程任务：Agent 在给定代码仓库、工具链、仿真能力和计算预算下，修改或实现求解器能力，并通过独立 Verifier 证明物理效果与数值质量。

### 1.2 评测对象与任务闭环

主要评测对象是 **Solver Harness**（规划、代码修改、工具调用、运行调试、证据归纳、预算管理与迭代策略的整体能力），而不是只评某个底层模型。典型闭环：

1. 提供基线引擎、任务描述、约束和固定预算；

2. Harness 检查代码与场景，制定实现计划；

3. 修改 solver / collision / contact / calibration / runtime 代码；

4. 运行测试、仿真和数值诊断，基于证据迭代；

5. 独立 Verifier 在干净环境中验证功能、物理响应、数值稳定性、性能和回归；

6. 按连续分数与硬门槛计算 reward，并保留完整运行轨迹。

### 1.3 设计原则

- **真实工程价值**：题目来自实际求解器研发痛点，交付结果能进入真实 solver roadmap，而非人为谜题。

- **可解且可控**：冻结引擎版本、输入数据、参数范围、硬件画像与接口；参考解在预算内可完成。

- **分层难度**：从局部 bug / feature 到跨模块算法设计，再到多目标系统优化。

- **可验证而非看起来正确**：隐藏测试、解析解、独立参考实现、物理不变量和回归集共同构成 verifier。

- **奖励可解释**：功能、物理正确性、鲁棒性、性能、工程质量分开计分；关键物理错误设置硬门槛。

- **防止 benchmark gaming**：训练集与隐藏集隔离，随机化初值/场景，检查硬编码、测试绕过和非确定性。

## 2. 任务难度分级与统一预算

| 等级 | 任务类型 | 预期 Harness 行为 | 建议预算（单次） |
| - | - | - | - |
| L1 — Debug | 定位局部缺陷、补齐小功能、修复回归 | 读代码、构造最小复现、修复、跑测试 | 30–60 分钟 / 低算力 |
| L2 — Component | 实现单个算法组件或改进数值质量 | 设计数据结构、算法实现、单元与场景验证 | 1–2 小时 / 单 GPU 或 CPU |
| L3 — System | 跨模块集成、性能/稳定性/精度权衡 | 规划分解、跨模块修改、消融与回归 | 2–4 小时 / 固定 GPU 配额 |
| L4 — Research-engineering | 病态问题、参数可辨识性、多目标权衡 | 形成假设、设计实验、迭代求解并提交证据 | 4–8 小时 / 固定 GPU 配额 |

预算必须同时定义 wall-clock、模型调用/token 上限、CPU 核数、GPU 型号与时长、内存、磁盘、仿真步数和外网权限。计时从任务环境可用开始，到最终提交冻结为止；超时按当前成果评分，不允许 verifier 使用 agent 未获得的额外调试预算。

## 3. 十个候选题目总览

| ID | 题目 | 等级 | 主要能力 | 业务价值 | MVP 优先级 |
| - | - | - | - | - | - |
| S01 | 接触摩擦求解稳定性与库仑摩擦正则化 | L2 | 接触模型、数值稳定性 | 真实抓取/推挤交互可靠性 | **P0** |
| S02 | 线缆静态形状与释放动态联合标定 | L3 | 逆问题、参数辨识、实验设计 | 线缆 sim2real 与 calibration | **P0** |
| S03 | 约束系统病态性与线性求解器鲁棒性 | L2–L3 | 稀疏线性代数、预条件、残差诊断 | 关节/接触约束收敛 | **P0** |
| S04 | 连续碰撞检测与高速运动防穿透 | L2 | CCD、几何算法 | 高速机械臂与薄物体交互 | P1 |
| S05 | 关节/闭环机构约束漂移控制 | L2 | 约束稳定化、积分器 | 机器人机构长期稳定运行 | P1 |
| S06 | 柔性体自碰撞与接触鲁棒性 | L3 | broad/narrow phase、自碰撞 | 布料、软体与线缆仿真 | P1 |
| S07 | GPU 批量仿真的吞吐与内存优化 | L3 | 并行化、内存布局、kernel profiling | 大规模训练与评测成本 | P1 |
| S08 | 自适应时间步长与能量/动量控制 | L3 | 时间积分、误差估计 | 刚柔耦合稳定性 | P2 |
| S09 | 低精度/混合精度求解器精度恢复 | L3 | FP32/FP64、条件数、迭代改进 | GPU 性能与数值可信度 | P2 |
| S10 | 多目标柔性体参数辨识与可辨识性诊断 | L4 | 优化、灵敏度、实验设计 | 自动标定与 Agent 诊断 | P2 |

难度与优先级是首轮产品化建议；每道题进入客户版本前需完成参考解跑通、隐藏测试校准和预算测量。

## 4. 候选题目详细设计

### S01 — 接触摩擦求解稳定性与库仑摩擦正则化（L2 / MVP）

**场景与起点**：提供刚体接触 solver 基线，包含法向冲量/力与切向摩擦处理；在低速滑动、静摩擦到动摩擦切换、接触法线变化时存在抖振或不连续响应。

**求解目标**：实现或修复满足库仑摩擦约束的接触更新，使法向不拉力、切向摩擦不超过摩擦锥，并在零速附近平滑过渡；在斜面静止、滑块起滑、堆叠和抓取推移场景中保持稳定。

**技术难点**：接触状态切换；法向与切向基构造；摩擦锥投影/正则化；时间步长与接触刚度耦合；避免以牺牲真实滑移行为换取数值稳定。

**参考解**：提供两种允许实现路线：A. 投影式 Coulomb friction cone / complementarity 近似；B. 小切向速度区间的速度正则化摩擦（连续过渡），并给出基线参数与稳定性说明。参考解必须同时通过静态摩擦与动态滑动用例。

**Verifier**：隐藏摩擦系数、斜面角度、质量和时间步长组合；检查法向力非负、摩擦锥不等式、静态不滑移阈值、动摩擦稳态速度/加速度、能量耗散符号、接触抖振统计；再跑堆叠/推移回归。对接触穿透与爆炸设置硬失败。

**Reward（100 分）**：物理约束 35（硬门槛）；场景行为 30；跨参数鲁棒性 15；性能 10；代码质量/测试 10。违反摩擦锥或出现非有限状态时总分封顶 20。

### S02 — 线缆静态形状与释放动态联合标定（L3 / MVP）

**场景与起点**：提供 3D rod/VBD 线缆模型、若干长度与初始形状的静态照片/中心线数据，以及释放摆动序列；基线仅能用单一弹性弯曲刚度拟合，无法同时解释静态形状和动态频率/阻尼。

**求解目标**：建立可复现的标定流程，识别弯曲刚度、扭转刚度、阻尼/松弛参数及必要的初始曲率；在训练长度上拟合，并对密封 holdout 长度/姿态给出可信预测。

**技术难点**：初始形状与材料参数耦合；静态与动态证据时间对齐；参数可辨识性；病态优化问题；优化器步长/sigma 选择；避免过拟合单一 take。

**参考解**：提供独立 float64 rod reference、已知参数合成数据、静态+动态联合目标函数、参数边界与多起点优化脚本；推荐 CMA-ES 与局部 LM/信赖域类方法组合，但不限定算法，只按泛化与验证结果评分。给出可复现的基准拟合参数区间而非唯一精确参数。

**Verifier**：训练集与 holdout 分离；中心线形状 RMS/max 误差；释放频率与阻尼比误差；不同线长迁移误差；参数扰动与多起点一致性；有限差分/半段长等数值复核；对密封 holdout 仅 verifier 可见。检测只拟合训练数据、硬编码输出和读取隐藏标签。

**Reward（100 分）**：holdout 预测 35（硬门槛）；训练拟合 20；参数可辨识/稳定性 15；数值复核 10；预算内效率 10；可复现报告与代码 10。holdout 不过线时总分封顶 50。

### S03 — 约束系统病态性与线性求解器鲁棒性（L2–L3 / MVP）

**场景与起点**：提供稀疏约束矩阵/质量矩阵和关节、接触混合场景；当前求解器在约束近冗余、质量比悬殊或接触拓扑变化时出现残差升高、迭代不收敛或 shift 失败。

**求解目标**：改进线性系统求解路径，使其在给定条件数/规模范围内稳定收敛，提供残差、迭代次数、正则化/shift 记录，并避免无理由地过度正则化。

**技术难点**：矩阵对称性与正定性判断；病态系统诊断；预条件器；pivot/shift 策略；精度与性能权衡；GPU kernel launch 与重试开销。

**参考解**：给出 CPU float64 稠密/稀疏可信 oracle、基线 PCG/Cholesky 路径、可选对角/块预条件与 shift ladder 参考实现；明确允许误差与失败回退行为。

**Verifier**：合成 SPD/近奇异/尺度悬殊矩阵 + 真实约束矩阵；检查相对残差、解误差、对称性、非有限值、收敛状态、shift 次数；固定种子并改变排序/尺度；在真实仿真中检查约束漂移和 GPU/CPU 一致性。

**Reward（100 分）**：正确性/残差 40（硬门槛）；鲁棒性 20；仿真约束效果 15；性能 15；诊断与回退可解释性 10。残差超阈值或静默返回错误解时封顶 30。

### S04 — 连续碰撞检测与高速运动防穿透（L2）

**求解目标**：为高速刚体/薄几何体补齐 CCD 或保守 advancement，减少离散碰撞检测在大速度、大步长下的 tunneling。

**难点**：扫掠体时间区间、TOI 求解、退化几何、接触法线连续性、性能开销与离散/连续路径切换。

**参考解**：基于 sphere/box/capsule 与平面/三角形的解析 TOI，加上通用迭代保守 advancement；提供容差与最大迭代策略。

**Verifier**：高速薄墙穿越、掠射、旋转长杆、不同 dt/速度缩放；检查最大穿透、TOI 误差、漏检率和性能。奖励：碰撞正确 45、场景通过 25、鲁棒性 15、性能 10、代码 5；穿透硬门槛。

### S05 — 关节/闭环机构约束漂移控制（L2）

**求解目标**：降低长时间仿真中关节位置/速度约束漂移，保证闭环机构运动学闭合且不引入明显能量异常。

**难点**：约束 Jacobian、稳定化项、Baumgarte/投影/XPBD 类策略差异、过约束与奇异位形。

**参考解**：提供约束残差定义、可信小规模 oracle、基线投影或稳定化策略及参数说明。

**Verifier**：单摆、双摆、四连杆与近奇异机构；测量位置/速度约束残差、能量漂移、轨迹误差、时间步长敏感性。奖励：约束质量 40、轨迹/能量 25、鲁棒性 20、性能 10、工程质量 5。

### S06 — 柔性体自碰撞与接触鲁棒性（L3）

**求解目标**：实现或改进布料/柔性体自碰撞检测与响应，减少穿透、抖振和拓扑变化引起的接触丢失。

**难点**：broad phase 候选生成、顶点-面/边-边距离、连续/离散接触、邻接排除、摩擦与接触池生命周期、GPU 并行冲突。

**参考解**：提供 CPU 几何 oracle、碰撞过滤规则、基线 BVH/grid broad phase、代表性 cloth/tet/cable 场景。

**Verifier**：折叠布料、绳结/线缆交叉、压缩体、不同网格分辨率；测穿透深度、漏检率、接触稳定性、吞吐和内存。奖励：几何正确 35、物理响应 30、鲁棒性 15、性能 15、代码 5。

### S07 — GPU 批量仿真的吞吐与内存优化（L3）

**求解目标**：在结果误差受控的条件下，提升多场景/多实例批量仿真的吞吐，降低显存峰值和无效 kernel launch。

**难点**：数据布局、稀疏工作负载、分组调度、临时 buffer 生命周期、图捕获约束、负载不均衡与可复现计时。

**参考解**：提供 profiler trace、固定场景规模阶梯、正确性基线、显存与耗时采集脚本；允许结构化 kernel fusion 或批处理方案。

**Verifier**：冷启动与热启动分开计时；小/中/大场景混合；检查数值差异、显存峰值、吞吐、尾延迟和无泄漏；避免通过减少仿真步数作弊。奖励：正确性门槛后按吞吐 35、显存 20、尾延迟 15、跨规模鲁棒性 15、代码质量 15。

### S08 — 自适应时间步长与能量/动量控制（L3）

**求解目标**：根据局部误差或接触事件自适应调整 dt，在给定误差预算下减少总计算量，并控制能量/动量漂移。

**难点**：误差估计器、事件检测、步长接受/拒绝、状态回滚、接触与约束耦合、确定性。

**参考解**：提供固定步长可信轨迹、误差估计基线、步长上下限和事件场景。

**Verifier**：自由落体、弹簧振子、碰撞、刚柔耦合；检查轨迹误差、能量/动量、步数与总耗时。奖励：精度 40、稳定性 25、效率 20、鲁棒性 10、工程质量 5。

### S09 — 低精度/混合精度求解器精度恢复（L3）

**求解目标**：在 GPU FP32 或混合精度路径中，通过残差修正、条件数感知或关键步骤提升精度，满足给定物理/数值误差门槛，同时优于全 FP64 的资源成本。

**难点**：舍入误差累积、条件数估计、残差精度、迭代改进失效检测、跨场景误差传播。

**参考解**：提供 FP64 oracle、FP32 基线、病态矩阵与真实场景集合，以及 iterative refinement 参考方案。

**Verifier**：矩阵残差、解误差、跨时间步漂移、不同尺度/条件数、FP32/FP64 对照；检查速度、显存与失败检测。奖励：精度 45、鲁棒性 20、性能 20、诊断 10、代码 5。

### S10 — 多目标柔性体参数辨识与可辨识性诊断（L4）

**求解目标**：对柔性体/线缆材料与阻尼参数进行多证据联合标定，自动报告不可辨识参数、参数相关性和建议追加实验。

**难点**：参数相关性、观测噪声、灵敏度矩阵、模型失配、训练/验证分离、实验设计与多目标优化。

**参考解**：提供独立 reference model、已知参数合成数据、观测噪声模型、灵敏度/可辨识性分析模板和基线优化器。

**Verifier**：参数恢复误差、holdout 预测、置信区间覆盖率、灵敏度秩/条件数诊断、追加实验建议的信息增益；使用隐藏参数和噪声种子。奖励：预测 30、可辨识性诊断 25、参数恢复 15、实验建议 15、效率/报告 15。

## 5. MVP 题目选择与首批交付建议

### 首批建议：S01 + S02 + S03

**S01 接触摩擦稳定性**：范围清晰、场景直观、物理约束可写成强 verifier，适合验证 Harbor 封装、预算控制、奖励函数和隐藏测试机制；能向客户展示 Agent 对真实物理效果的影响。

**S02 线缆联合标定**：体现 Solver 团队独有的专业壁垒，覆盖物理建模、逆问题、优化器、数据证据与 holdout 泛化；也是区分“会写代码”与“会做仿真研发”的高价值题。

**S03 约束线性系统鲁棒性**：更接近底层数值 solver 核心，能用矩阵 oracle 与真实仿真双层验证；适合评估 Harness 的诊断、实验设计、数值分析和性能权衡能力。

三题组合覆盖物理模型、逆问题和数值内核三个不同能力面，难度分别为 L2、L3、L2–L3，适合形成客户演示梯度。第一批先各做一个标准任务，再做参数/场景随机化版本，避免一开始就铺开十题。

### MVP 验收样板

每道 MVP 至少交付：一个公开样例任务、一个隐藏测试变体集、可执行参考解、Verifier 与评分脚本、预算画像、标准运行轨迹、失败案例、任务卡（能力维度/难度/预期耗时/已知限制）。必须先证明参考解在目标预算内稳定过关，再开放给客户。

## 6. Harbor 环境工程化规范

### 6.1 目录结构建议

以 Harbor task 为最小可分发单元；一个题目可有多个 task variant（难度、参数、场景不同），但共享版本化环境镜像与评测组件。

```text
solver-rl-envs/
  README.md
  tasks/
    s01-contact-friction-l2/
      task.toml
      instruction.md
      environment/
        Dockerfile
        setup.sh
        assets/                 # 固定公开输入，不放隐藏标签
      solution/
        solve.sh                # 参考 Agent 解法入口
        reference/              # 可选参考实现/说明
      tests/
        test.sh                 # Harbor verifier 入口
        public/
        hidden/                 # 运行时挂载，不进入 agent 可见镜像
      reward/
        score.py
      docs/
        task_card.md
        verifier_spec.md
        budget.md
  shared/
    solver_runtime/
    physics_oracles/
    scoring/
  ci/
    validate_task.py
```

该目录为项目约定，最终字段与入口必须以所锁定 Harbor 版本的官方 schema/runner 为准；不得把本约定误称为 Harbor 强制目录。

### 6.2 Harbor 元数据与运行契约

- `task.toml`：声明 task id、名称、版本、难度、类别、标签、预计时长、资源需求、环境构建信息与必要的评测元数据；字段名按所锁定 Harbor schema 校验，不自行发明 runner 不识别的字段。

- `instruction.md`：只描述 Agent 可见的目标、仓库入口、可修改范围、预算、提交要求和允许使用的工具；不得泄露隐藏测试、参考参数或 verifier 内部阈值。

- `environment/`：Dockerfile 固定 OS、编译器、Python/CUDA/驱动兼容层、Newton/solver commit、依赖和数据；构建必须可缓存、可重现，不在运行时访问不受控外网。

- `solution/solve.sh`：参考解入口，必须从干净 checkout 可执行；记录必要的环境变量与产物路径，不得依赖开发者本机状态。

- `tests/test.sh`：统一 verifier 入口，非零退出代表硬失败；输出机器可读 JSON 评分明细与简明日志。隐藏测试在隔离阶段注入。

- `reward/score.py`：把 verifier 的原始指标映射为 0–100 reward；确定性、版本化、可单测；硬门槛与连续分数分开。

- 每个 task 必须包含 `README/task_card`、预算说明、输入输出 schema、参考解说明、测试清单、已知限制和版本变更记录。

### 6.3 Agent 可见/不可见边界

**Agent 可见**：instruction、源代码、公开场景与数据、公开测试、API 文档、编译/运行工具、剩余预算和自身运行日志。

**Agent 不可见**：隐藏 holdout 数据、隐藏参数、评分阈值的精确实现、隐藏测试源码、参考解中可直接泄漏答案的产物、其他 Agent 的轨迹。

Verifier 在独立容器或独立权限域中运行；隐藏数据通过只读挂载或评测服务注入。Agent 不能修改 verifier、读取隐藏目录、覆盖评分文件、访问宿主机 GPU 管理接口或通过网络外传数据。

### 6.4 可复现性与安全

- 固定 Git commit、镜像 digest、依赖锁文件、数据版本、随机种子策略和硬件规格。

- 每次 run 保存 task/version、agent/harness/model 版本、资源使用、命令、stdout/stderr、修改 diff、测试结果、reward JSON 和最终提交 hash。

- 禁止网络下载未锁定依赖；限制进程、文件系统、GPU、内存、CPU、磁盘和 wall-clock；检测后台进程与测试篡改。

- 随机任务变体必须由 verifier seed 生成并记录 seed；公开种子用于复现，隐藏 seed 用于泛化评测。

- 参考解不得作为 Agent 初始工作区中的可读答案；可在 CI 专用环境运行。

## 7. Verifier 与奖励系统统一设计

### 7.1 四层验证

1. **接口/工程层**：构建成功、API/ABI 正确、格式与边界检查、无非法文件修改、无测试绕过。

2. **算法/数值层**：解析解或高精度 oracle、残差、收敛、误差阶、稳定性、有限值与不变量。

3. **物理/任务层**：真实仿真场景、接触/约束/能量/轨迹指标、holdout 场景与参数泛化。

4. **系统/资源层**：wall-clock、GPU/CPU、显存、吞吐、确定性、崩溃与资源泄漏。

### 7.2 奖励建议

统一以 0–100 作为归一化展示分数，但底层保留逐项原始指标。推荐：功能正确性 25、物理/数值正确性 35、鲁棒性与泛化 15、性能与预算 15、工程质量与可复现性 10。不同题目可调整权重；不得为统一权重牺牲领域有效性。

硬门槛示例：非有限状态、违反关键物理约束、隐藏测试失败、测试篡改、超资源预算时触发封顶或零分；硬门槛应在任务卡明确列出。奖励要对“接近成功”保持梯度，但不能让速度提升抵消物理错误。

### 7.3 Verifier 反作弊与鲁棒性

- 至少包含公开测试、隐藏测试、随机化变体和跨规模测试；隐藏集定期轮换。

- 对输出轨迹而非仅最终状态评分；检测常数输出、硬编码样本、跳过仿真、删减步数、修改测试、识别隐藏数据路径等行为。

- 对性能优化任务，验证工作量等价（相同步数、精度和任务完成量）；计时隔离编译、冷启动和热启动。

- 同一提交重复运行多次，报告均值、方差和最差表现；对非确定性任务使用统计置信区间。

## 8. 质量验收标准（发布 Gate）

| Gate | 必须满足 | 证据 |
| - | - | - |
| G0 任务定义 | 目标、输入输出、可修改范围、难度、预算和成功条件无歧义 | Task Card + spec review |
| G1 可解性 | 参考解从干净环境在预算内成功；至少两次独立复跑 | Run artifacts + reference report |
| G2 Verifier 有效性 | 正例通过、典型错误失败；边界样例覆盖；无明显误判 | Mutation tests + confusion matrix |
| G3 物理/数值有效性 | 与独立 oracle 或解析解对齐；关键物理门槛有理论/实验依据 | Oracle comparison + physical report |
| G4 隐藏集泛化 | 训练/公开集与隐藏集隔离；随机变体不过拟合 | Holdout report |
| G5 预算与性能 | 参考解和基线在规定预算内；资源统计完整 | Budget profile |
| G6 Harbor 兼容 | 目标 Harbor 版本可 build/run/score；任务元数据 schema 通过校验 | Harbor CI report |
| G7 安全与复现 | 隔离、权限、日志、镜像和版本可追溯 | Security checklist + run manifest |
| G8 客户可交付 | 文档、示例轨迹、评分解释、限制和版本策略齐全 | Release bundle |

发布标准：G0–G8 全部通过；任何 verifier 不能独立复现、隐藏数据泄漏或物理 oracle 不可信的问题均阻断发布。

## 9. 团队分工与职责边界

| 角色 | 主要职责 | 交付物 | 不负责 |
| - | - | - | - |
| Solver 题目负责人（物理/算法专家） | 从真实研发痛点抽象任务；定义正确性、边界、参考解与物理 oracle | Task Spec、参考解、物理验收标准 | Harbor 平台通用基础设施 |
| RL Env 工程负责人 | 将题目工程化为 Harbor task；环境镜像、入口、资源限制、CI | task.toml、Dockerfile、instruction、runner 集成 | 单独裁定物理正确性 |
| Verifier/评测负责人 | 设计隐藏测试、oracle、评分、反作弊和统计分析 | test.sh、score.py、验证报告 | 仅凭 agent 自述判分 |
| Harness/Agent 负责人 | 定义 Harness 可用工具、预算反馈、轨迹记录和 agent 适配 | Harness adapter、run manifest、演示轨迹 | 修改隐藏 verifier 或测试数据 |
| 项目/交付负责人 | 排期、客户需求对齐、版本管理、质量 Gate、演示材料 | Roadmap、release notes、客户样例包 | 绕过技术验收压缩 Gate |

**建议责任分配**：题目负责人对“题目值得做且物理上正确”负责；RL Env 工程对“可运行、可复现、符合 Harbor 契约”负责；Verifier 负责人对“分数可信且抗投机”负责；Harness 负责人对“预算与运行过程可观测”负责。三方共同签署发布 Gate。

## 10. 分阶段研发与交付路线图

| 阶段 | 时间建议 | 工作重点 | 交付与退出条件 |
| - | - | - | - |
| Phase 0 — 定义与校准 | 第 1 周 | 冻结 Harbor 版本/schema；确认客户目标、硬件预算、评分口径；细化 S01/S02/S03 spec | 3 份 Task Card、统一模板、预算协议、风险清单 |
| Phase 1 — 单题纵向打通 | 第 2 周 | 优先 S01：环境、参考解、Verifier、reward、CI、示例 Harness run | S01 从干净环境 build/run/score 全链路通过 |
| Phase 2 — MVP 三题 | 第 3–4 周 | 并行完成 S02、S03；建立共享 oracle、日志与评分库 | 三题达到 G0–G8；每题至少一个公开与一个隐藏变体 |
| Phase 3 — 客户 Sample Pack | 第 5 周 | 整理难度梯度、演示轨迹、失败案例、资源画像与客户说明 | 可交付的 Harbor bundle、评分报告、运行说明、演示视频/日志 |
| Phase 4 — 扩展与 RL 训练适配 | 第 6–8 周 | 推进 S04–S07；根据客户训练反馈调 reward、难度和任务随机化 | 形成 6–7 个可用 task；统计区分不同 Harness 能力 |
| Phase 5 — 产品化 | 第 9 周起 | 推进 S08–S10；版本兼容、任务池治理、难度校准和持续回归 | 稳定版本、版本策略、质量看板与持续发布流程 |

排期为建议基线，需按可用人力与客户交期调整；不以“题目数量”替代 Gate 通过率。

## 11. 首批执行清单（建议）

- [ ] 锁定 Harbor 版本与官方 task schema，完成一个最小空任务 smoke test。

- [ ] 确认统一 Docker 基础镜像、Newton/solver commit、CUDA/编译器组合与资源配额。

- [ ] 为 S01 编写 Task Card、物理约束清单、公开/隐藏场景矩阵和参考解验收。

- [ ] 为 S02 冻结 evidence 数据、参考 rod、训练/holdout 划分、参数范围和指标定义。

- [ ] 为 S03 冻结矩阵族、oracle、残差门槛、真实仿真约束指标与性能测量方式。

- [ ] 建立统一 reward JSON schema、run manifest、日志归档和结果复现命令。

- [ ] 运行至少一个强 Harness、一个普通 Harness 和一个弱基线，检查任务区分度与预算合理性。

- [ ] 根据 pilot 结果校准难度与 reward，避免任务过难导致全零分或过易导致满分饱和。

## 12. 主要风险与待决策项

| 风险/待决策 | 影响 | 建议处理 |
| - | - | - |
| Harbor schema / runner 版本差异 | task 无法被客户 runner 识别 | Phase 0 锁版本；按官方 schema 做 CI，不把内部约定当标准 |
| 任务过大或参考解不稳定 | 预算内不可解，RL reward 稀疏 | 先做小而完整的纵向 MVP；参考解多次复跑 |
| Verifier 与参考解同源 | 错误实现被共同认可 | 独立 oracle、解析解、不同算法实现交叉验证 |
| 物理真实性不足 | 高分不代表工程能力 | 加入真实场景与 holdout，不只看单元测试 |
| reward gaming | Agent 针对指标投机 | 隐藏变体、轨迹验证、工作量等价检查和反作弊 |
| 任务间分数不可比 | 客户无法解释能力差异 | 分题报告原始指标；跨题只比较标准化能力维度，不简单排名 |
| GPU 资源波动 | 结果不可复现 | 固定硬件池或按设备分层归一化；冷/热启动分开统计 |

**需要项目启动会确认**：客户预期 Harbor 具体版本；目标 Agent/Harness 与调用接口；单题 wall-clock/token/GPU 预算；是否允许网络；首批客户样例的交付日期与公开范围；是否要求 RL 训练 reward 与评测 reward 使用同一版本。

## 附录 A — 每题 Task Card 必填模板

1. Task ID / Version / Difficulty / Capability tags

2. 业务背景与真实研发痛点

3. Agent 可见起始仓库、输入数据、工具与 API

4. 求解目标、约束、不可修改范围、提交产物

5. 成功标准与硬失败条件

6. 公开测试、隐藏测试、holdout 与随机化维度

7. 参考解策略、已知可行实现、参考运行时间

8. Verifier 指标、oracle 来源、容差依据与误判风险

9. Reward 分项、归一化方法、封顶/归零规则

10. 资源预算、硬件画像、超时处理

11. 版本、依赖、数据许可、安全边界与复现命令

12. 已知限制、失败案例与后续扩展方向

## 附录 B — 统一评分输出建议

Verifier 输出结构化 JSON，至少包含：`task_id`、`task_version`、`run_id`、`commit_hash`、`passed`、`hard_failures`、`metrics`、`subscores`、`reward`、`resource_usage`、`seed_manifest`、`artifact_paths`。每个 metric 同时保存原始值、阈值、归一化分数和测量单位；reward 计算必须可由原始 JSON 离线重算。

## 附录 C — 参考资料与规范核验

Harbor 的实际 task 元数据字段、目录约定和 runner 行为必须在 Phase 0 以项目锁定版本的官方文档/源码为准。本 Page 中的目录树是 Solver RL Env 项目建议布局，不代表 Harbor 官方强制结构。

## 附录 D — Harbor 官方任务契约核对（2026-11-25）

根据 Harbor Framework 当前官方 task guide 与 task-creator 文档，标准单步任务的核心结构为 `task.toml`、`instruction.md`、`environment/`（通常含 `Dockerfile`）、`tests/test.sh`，以及可选的 `solution/solve.sh`。这意味着上文 `docs/`、`reward/`、`shared/`、`ci/` 等属于 Solver RL Env 仓库级组织建议，不应误放进 Harbor 必需字段或误认为 runner 会自动执行它们。

### D.1 最小 Harbor task 结构

```text
s01-contact-friction-l2/
  task.toml
  instruction.md
  environment/
    Dockerfile
    assets/                 # 仅放 Agent 可见输入
  solution/                 # 可选，作者侧 Oracle
    solve.sh
  tests/
    test.sh
    test_metrics.py         # 可选测试模块
    Dockerfile              # 可选：独立 verifier 环境
```

### D.2 `task.toml` 字段约束

以锁定版本的 Harbor schema 为准；当前官方示例使用 `[task]`（name/version/description/keywords）、`[metadata]`（difficulty/category/tags 等）、`[agent]`、`[verifier]`、`[environment]` 等 section。资源字段通常包括 `cpus`、`memory_mb`、`storage_mb`、`gpus`、`gpu_types`、`allow_internet` 与 build/agent/verifier timeout。不同 Harbor 版本的 timeout section 与网络字段可能变化，必须用目标版本 CLI/schema 校验，禁止自行添加 runner 不识别的字段。不要将本项目的 L1–L4 原样写入 Harbor 的 difficulty 枚举；可映射为 easy/medium/hard，并在 task Card 中保留内部等级。

### D.3 Verifier reward 输出契约

`tests/test.sh` 是 verifier 入口。它应在 `/logs/verifier/reward.txt` 写入数值 reward，或按目标版本支持的 JSON 形式写入 `/logs/verifier/reward.json`；不可只把分数打印到 stdout。推荐在 `test.sh` 中调用独立 Python 测试与评分模块，并保存详细 metrics/artifacts。Agent 工作阶段与 verifier 阶段应隔离；当任务需要保护隐藏测试时，优先使用 Harbor 支持的 separate verifier environment / verifier image 模式，并确认隐藏测试没有被 COPY 进 Agent 镜像或暴露在共享工作目录。

### D.4 GPU 任务注意事项

GPU 任务必须核实 Harbor runner 对 GPU provider、设备透传、CUDA runtime、驱动兼容和资源声明的实际支持。Dockerfile 负责环境依赖；若使用 compose 或独立 verifier 容器，按目标 Harbor 版本的 GPU task 示例放置配置。不得假设 `gpus` 声明就自动保证任意宿主机 GPU 可用。

### D.5 发布前 Harbor 命令验收

- `harbor tasks init` 生成模板，按目标版本生成而非手工猜测 schema。

- 使用 Harbor task validation/check 命令验证目录、字段与文件契约。

- `harbor run` 在干净环境运行参考解，确认 reward 文件实际生成且值可解析。

- 用故意错误的提交验证 verifier 会失败；检查 verifier error 与真实零分可区分。

- 在独立 verifier 模式下验证隐藏数据不可见；保存完整 run logs 与 reward artifacts。

官方依据：Harbor Framework 文档 *Creating Tasks*（[https://github.com/harbor-framework/docs/blob/main/guides/creating-tasks.mdx）与](https://github.com/harbor-framework/docs/blob/main/guides/creating-tasks.mdx）与) Harbor 仓库 *create-task skill*（[https://github.com/harbor-framework/harbor/blob/main/skills/create-task/SKILL.md）。](https://github.com/harbor-framework/harbor/blob/main/skills/create-task/SKILL.md）。)
