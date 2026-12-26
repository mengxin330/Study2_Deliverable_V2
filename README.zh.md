# Study 2B —— 按放置取延迟

**[English](README.md) | 中文**

连接 (i, j) 的延迟是它两个神经元在 mesh 上的位置的函数：`d_ij = D[core(i), core(j)]`。
64×64 的核对表替代 256×256 的逐连接表（393,216 bit），路由器不持包。
**要回答的问题是每个模型的精度代价。**

## 设置

**放置（Step 1）。** 放置固定。“Study 2 的最佳放置”取自更新后的 Study 2
（它的 `sample_single` 判据，损失 ≤ 1.0 点）：**单层 90 %** 放置
`placement_k3_mix90pct_cap16_retrained`（6,687 条吸收，54 核）。早先的选择
`placement_k3_double100pct_cap16_retrained`（9,414 条吸收，51 核）也训了，
因为它是 Study 2 之前的“最佳”。下面两套结果都报。placement 文件随本仓库
放在 `placements/` 下
（`placement_k3_double100pct_cap16_retrained.npz`、
`placement_k3_mix90pct_cap16_retrained.npz`）。

**模型（Steps 2 和 4）。**

| 模型 | 延迟 | 延迟参数 |
|---|---|---|
| A | `d_ij = D[core(i), core(j)]` | D：64×64 = 4,096 |
| B | `d_ij = D[core(i), core(j)] + r_ij`，`r_ij` 取 0..3（2-bit） | D + 残差：4,096 + 65,536 = 69,632 |

另外报了 3-bit 残差变体（0..7）。可训练总参数：A 177,684；B 243,220。
所有模型里，延迟由目标核根据包里的源地址应用；spike 窗口保留；路由器不持包。

**训练（Step 3）。** 设置同 `per_syn_T100_good`：T = 100、10 epochs、seed 1111、
batch 40、纯 torch v2 kernel、sigma 退火同 Study 1。残差 logits 从 0 开始
（所以 B 的起点就是 A），并使用 clip + straight-through 取整。

**限制。** 本研究所有结果都来自单个训练 seed（seed 1111）。

**阈值（Step 5，训练前设定）。** 模型的测试精度在 CPU 上与逐连接基线
`per_syn_T100_good`（**90.4240 %**）相差 **1.0 点以内**才被接受：
即至少 **89.4240 %**。

**基线。** 逐连接模型就是 Study 1 的 T=100 延迟 checkpoint
（`Study1_Deliverable_v2` 里的 `checkpoints/delay_T100/best.pth`；与 Study 2 的
`per_syn_T100_good` 逐字节相同），CPU、同口径：**90.4240 %**，延迟表 **393,216 bit**。
它的健康版隐藏层 spike 导出是 Study 1 的
`checkpoints/spikes/spikes_delay_T100.npz`。

## 存储（Step 6）

| 模型 | 延迟存储（bit） | 相对 per-synapse |
|---|---|---|
| per-synapse | 393,216 | — |
| A | **24,576**（64×64×6） | −93.75 % |
| B 2-bit | **155,648**（24,576 + 65,536×2） | −60.4 % |
| B 3-bit | **221,184**（24,576 + 65,536×3） | −43.8 % |

**内存占比。** 延迟相关存储包括延迟表 + 每个目标核的窗口副本（窗口是延迟实际生效的
地方）。权重按每个参数 32 bit（Study 1 §5.3）：非延迟参数四个模型都是 173,588 个
→ 5,554,816 bit。

**双层 100 % 放置（51 核）**

| 模型 | 权重（bit） | 延迟表（bit） | 窗口副本（bit） | 总内存（bit） | 延迟占比 | 窗口占比 |
|---|---|---|---|---|---|---|
| per-synapse | 5,554,816 | 393,216 | 822,528 | 6,770,560 | 5.81 % | 12.15 % |
| A | 5,554,816 | 24,576 | 796,416 | 6,375,808 | 0.39 % | 12.49 % |
| B 2-bit | 5,554,816 | 155,648 | 809,472 | 6,519,936 | 2.39 % | 12.42 % |
| B 3-bit | 5,554,816 | 221,184 | 822,528 | 6,598,528 | 3.35 % | 12.47 % |

**单层 90 % 放置（54 核）**

| 模型 | 权重（bit） | 延迟表（bit） | 窗口副本（bit） | 总内存（bit） | 延迟占比 | 窗口占比 |
|---|---|---|---|---|---|---|
| per-synapse | 5,554,816 | 393,216 | 870,912 | 6,818,944 | 5.77 % | 12.77 % |
| A | 5,554,816 | 24,576 | 801,792 | 6,381,184 | 0.39 % | 12.56 % |
| B 2-bit | 5,554,816 | 155,648 | 815,616 | 6,526,080 | 2.39 % | 12.50 % |
| B 3-bit | 5,554,816 | 221,184 | 857,088 | 6,633,088 | 3.33 % | 12.92 % |

**spike 窗口存储。** 下面的窗口读假设每个目标核都有自己的一份 spike 窗口副本：
`n_cores × 256 × (L−1)` bit（L = win_slots）。一份是 `256 × (L−1)` bit。

| 模型 | L（双层 100 % / 单层 90 %） | 一份（bit） | 副本合计，双层 100 %（51 核） | 副本合计，单层 90 %（54 核） |
|---|---|---|---|---|
| per-synapse | 64 / 64 | 16,128 | 822,528 | 870,912 |
| A | 62 / 59 | 15,616 / 14,848 | 796,416 | 801,792 |
| B 2-bit | 63 / 60 | 15,872 / 15,104 | 809,472 | 815,616 |
| B 3-bit | 64 / 63 | 16,128 / 15,872 | 822,528 | 857,088 |

**为什么每个目标核都要复制一份窗口。** 窗口查询是核内 SRAM 读：第 t 步，目标核
c 从源神经元 i 的窗口行读 `spike_i[t − d_ij]`。如果窗口只存一份，其他每个目标核
都得经 NoC 去取这一行：每步 256×54 = 13,824 次请求、每样本约 1.38 M 次、平均
约 5.5 跳——光请求链路约 26 µJ/推理（回 64-bit 还要翻倍）。每个目标核复制一份
后，查询就是本地访问：窗口读 1.024 µJ/推理。代价是副本
（`n_cores × 256 × (L−1)` bit，占模型总内存 12–13 %）及其漏电（约 0.3 µJ/推理）。
所以复制是用存储换“查询本地化”。

## 精度（Step 6）

CPU，同一个测试集（2,264 个样本），sigma 口径同基线。
Δ 相对逐连接基线 90.4240 %。

**双层 100 % 放置**（`placement_k3_double100pct_cap16_retrained`）

| 模型 | 测试精度 | Δ（点） | 1.0 点内 |
|---|---|---|---|
| per-synapse | 90.4240 % | — | — |
| A | 88.5526 % | −1.8714 | ✗ |
| B 2-bit | 89.2105 % | −1.2135 | ✗ |
| B 3-bit | 90.3509 % | −0.0731 | ✅ |

**单层 90 % 放置**（`placement_k3_mix90pct_cap16_retrained`）

| 模型 | 测试精度 | Δ（点） | 1.0 点内 |
|---|---|---|---|
| per-synapse | 90.4240 % | — | — |
| A | 89.0205 % | −1.4035 | ✗ |
| B 2-bit | 89.5322 % | −0.8918 | ✅ |
| B 3-bit | 89.0497 % | −1.3743 | ✗ |

2-bit/3-bit 的名次在两个放置之间翻转了（双层 100 %：3-bit 通过；单层 90 %：2-bit 通过）。
两次都是单 seed；两者相差 0.45 点 = 11 个测试样本。

## 延迟能量（Step 6）

每次推理，µJ。单价同 Study 1：E_ACC = 10 pJ 每次 SRAM 访问，
P_LEAK = 11.9 nW/bit，F = 2 GHz，T = 100。

**为什么每步都要查窗口。** 窗口为每个源神经元保存了它过去 `L−1` 个时间步的
spike（每个时间步 1 bit）。第 t 步，目标神经元 j 的输入是
`Σ_i W_ij · spike_i[t − d_ij]`。延迟 `d_ij` 是一个固定的偏移量，但 `t − d_ij`
每一步向前走一格；窗口本身也每步移入一个新的 spike 位——同一个偏移位置上，位
的内容每一步都不一样：第 t 步在那里读到的是 `spike_i[t − d_ij]`，第 t−1 步读到的
则对应另一个时刻。窗口是这些历史位的唯一存放处，延迟后的 spike 没有另存，因此
每一步的输入，只能回到窗口、按 `t − d_ij` 去取这一位——每条连接每步一次，这就是
“每步都查”的来历。

**按目标核分组（每步全扫）。** 读按目标核分组：一组 = 一个目标核，包含它的 k 个
hidden2 神经元对全部 256 个源神经元的数据；字在这一组内跨源神经元打包（例如一个字
装 10 个 6-bit 延迟或 32 个 2-bit 残差）。每个时间步，每个目标核从自己的本地存储
读它的 k 个 hidden2 神经元对全部 256 个源神经元所需的数据：不做事件过滤、一步内
不重复读。值按 64-bit 字打包：6-bit 延迟 10 个/字；2-bit 残差 32 个/字；3-bit
残差 21 个/字；6-bit D 10 个/字；窗口查询位 64 个/字。k = 该目标核的 hidden2
神经元数（k = 1–16；单层 90 % 平均 4.74，双层 100 % 平均 5.02），每核每步字数：

- per-synapse 延迟：ceil(256k/10)；spike 窗口：ceil(256k/64)（每连接一位）。
- A：D ceil(54/10)；spike 窗口 ceil(256/64)（每个源神经元一位：同一个 D 服务该核
  全部 k 个目标神经元）。
- B 2-bit：残差 ceil(256k/32) + D ceil(54/10)；spike 窗口 ceil(256k/64)。
- B 3-bit：残差 ceil(256k/21) + D ceil(54/10)；spike 窗口 ceil(256k/64)。

下面的数来自真实 placement（单层 90 % 54 核、双层 100 % 51 核），逐核向上取整。
每步字数（单层 90 %）：延迟 6,579 / 324 / 2,372 / 3,472，窗口 1,024 / 216 /
1,024 / 1,024，依次为 per-synapse / A / B 2-bit / B 3-bit。窗口每个目标核复制
一份（见存储）；它的漏电计入下面的全能量表。

| | per-synapse | A | B 2-bit | B 3-bit |
|---|---|---|---|---|
| window_read µJ（双层 100 %） | 1.024 | 0.204 | 1.024 | 1.024 |
| table_read µJ（双层 100 %） | 6.576 | 0.306 | 2.354 | 3.456 |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0553 | 0.0787 |
| window_read µJ（单层 90 %） | 1.024 | 0.216 | 1.024 | 1.024 |
| table_read µJ（单层 90 %） | 6.579 | 0.324 | 2.372 | 3.472 |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0559 | 0.0789 |

**延迟表漏电**只算延迟表本身（`delay_bits × P_LEAK × t_inf`）；下面全能量表的 `leak` 列是
整个 SRAM 的漏电（state + window 副本 + delay）。

**全部能量。** 总能量 = synaptic + neuron + state + window_read + table_read +
leak_sram + comm，权重驻留、延迟表与每个目标核的窗口副本在 SRAM。权重漏电单列
（不计入总能量）；若权重也在 SRAM，则再加上 `weight_read = SOP × 10 pJ`。

**双层 100 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window 副本+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.576 | 0.443 | 2.430 | **15.163** | — | 4.534 | **17.267** | — |
| A | 3.467 | 0.236 | 1.024 | 0.204 | 0.306 | 0.304 | 2.449 | **7.989** | **−7.174（−47.3 %）** | 4.559 | **10.099** | **−7.168（−41.5 %）** |
| B 2-bit | 3.392 | 0.236 | 1.024 | 1.024 | 2.354 | 0.349 | 2.469 | **10.848** | −4.315（−28.5 %） | 4.394 | **12.773** | −4.494（−26.0 %） |
| B 3-bit | 3.397 | 0.236 | 1.024 | 1.024 | 3.456 | 0.377 | 2.443 | **11.956** | −3.207（−21.1 %） | 4.416 | **13.929** | −3.338（−19.3 %） |

**单层 90 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window 副本+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.579 | 0.460 | 2.662 | **15.415** | — | 4.784 | **17.537** | — |
| A | 3.455 | 0.236 | 1.024 | 0.216 | 0.324 | 0.305 | 2.727 | **8.287** | **−7.128（−46.2 %）** | 4.716 | **10.276** | **−7.261（−41.4 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 1.024 | 2.372 | 0.355 | 2.767 | **11.210** | −4.205（−27.3 %） | 4.775 | **13.218** | −4.319（−24.6 %） |
| B 3-bit | 3.406 | 0.236 | 1.024 | 1.024 | 3.472 | 0.390 | 2.683 | **12.235** | −3.180（−20.6 %） | 4.637 | **14.189** | −3.348（−19.1 %） |

两张表里，合并与不合并之间只有 comm 一项不同；Δ 相对 per-syn 是在同一 comm 口径下
模型总能量减去 per-synapse 总能量。权重漏电单列（不计入总能量）：
双层 100 % 下 1.995 / 2.016 / 1.973 / 1.976 µJ，单层 90 % 下 1.995 / 2.009 / 1.996 /
1.981 µJ，依次对应 per-synapse / A / B 2-bit / B 3-bit。若权重也在 SRAM，则总能量加
`weight_read = SOP × 10 pJ`：双层 100 % 为 53.285 / 46.510 / 48.541 / 49.700 µJ，
单层 90 % 为 53.538 / 46.678 / 49.342 / 50.085 µJ（合并列）。

**老师 Item 2 要的表 —— 单层 90 % 放置、合并包、每次推理 µJ：**

| 模型 | synaptic | neuron | state | window read | table read | leak（state+window 副本+delay） | comm | **total** | 相对 per-synapse |
|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 1.024 | 6.579 | 0.460 | 2.662 | **15.415** | — |
| A | 3.455 | 0.236 | 1.024 | 0.216 | 0.324 | 0.305 | 2.727 | **8.287** | **−7.128（−46.2 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 1.024 | 2.372 | 0.355 | 2.767 | **11.210** | −4.205（−27.3 %） |

权重驻留；权重漏电单列，同上。

其它每推理数字（双层 100 % / 单层 90 %）：rec_ops 1,202,608（两者相同）；
t_inf 30.18 µs（per-synapse）；A 30.49 / 30.39；B 2-bit 29.85 / 30.19；B 3-bit
29.89 / 29.97 µs；窗口槽 L = 64 / 64（per-synapse）、62 / 59（A）、63 / 60
（B 2-bit）、64 / 63（B 3-bit）。

**按 (源神经元, 目标核) 分组（每步全扫）。** 同样的每步读取，按 (源神经元, 目标核)
组来数：每个源神经元 × 每个目标核是一组；字只在组内打包（不跨源神经元、也不跨目标
核）。窗口：该组的 k 个 1-bit 查询 = 每组 1 字（每步 256 × n_cores 字）；per-synapse
延迟每组 ceil(6k/64) 字；B 残差每组 1 字；D 每 (源核, 目标核) 每步 1 字。窗口用每
目标核一份副本（存储与漏电同上）。

| | per-synapse | A | B 2-bit | B 3-bit |
|---|---|---|---|---|
| window_read µJ（双层 100 %） | 13.056 | 13.056 | 13.056 | 13.056 |
| table_read µJ（双层 100 %） | 14.592 | 2.601 | 15.657 | 15.657 |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0553 | 0.0787 |
| window_read µJ（单层 90 %） | 13.824 | 13.824 | 13.824 | 13.824 |
| table_read µJ（单层 90 %） | 15.360 | 2.916 | 16.740 | 16.740 |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0559 | 0.0789 |

**全部能量。** 总能量 = synaptic + neuron + state + window_read + table_read +
leak_sram + comm，权重驻留、延迟表与每个目标核的窗口副本在 SRAM。

**双层 100 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window 副本+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.056 | 14.592 | 0.443 | 2.430 | **35.211** | — | 4.534 | **37.316** | — |
| A | 3.467 | 0.236 | 1.024 | 13.056 | 2.601 | 0.304 | 2.449 | **23.136** | **−12.075（−34.3 %）** | 4.559 | **25.246** | **−12.070（−32.3 %）** |
| B 2-bit | 3.392 | 0.236 | 1.024 | 13.056 | 15.657 | 0.349 | 2.469 | **36.183** | +0.972（+2.8 %） | 4.394 | **38.108** | +0.792（+2.1 %） |
| B 3-bit | 3.397 | 0.236 | 1.024 | 13.056 | 15.657 | 0.377 | 2.443 | **36.189** | +0.978（+2.8 %） | 4.416 | **38.162** | +0.846（+2.3 %） |

**单层 90 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window 副本+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.824 | 15.360 | 0.460 | 2.662 | **36.996** | — | 4.784 | **39.118** | — |
| A | 3.455 | 0.236 | 1.024 | 13.824 | 2.916 | 0.305 | 2.727 | **24.487** | **−12.509（−33.8 %）** | 4.716 | **26.475** | **−12.643（−32.3 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 13.824 | 16.740 | 0.355 | 2.767 | **38.378** | +1.382（+3.7 %） | 4.775 | **40.385** | +1.267（+3.2 %） |
| B 3-bit | 3.406 | 0.236 | 1.024 | 13.824 | 16.740 | 0.390 | 2.683 | **38.303** | +1.307（+3.5 %） | 4.637 | **40.258** | +1.139（+2.9 %） |

权重漏电单列（不计入总能量）：双层 100 % 下 1.995 / 2.016 / 1.973 / 1.976 µJ，
单层 90 % 下 1.995 / 2.009 / 1.996 / 1.981 µJ。若权重也在 SRAM，则总能量加
`weight_read = SOP × 10 pJ`：双层 100 % 为 73.333 / 61.657 / 73.876 / 73.933 µJ，
单层 90 % 为 75.119 / 62.878 / 76.510 / 76.153 µJ（合并列）。

**老师 Item 2 格式的表（同样的格式，按源神经元分组）—— 单层 90 %、合并包、每次推理 µJ：**

| 模型 | synaptic | neuron | state | window read | table read | leak（state+window 副本+delay） | comm | **total** | 相对 per-synapse |
|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 13.824 | 15.360 | 0.460 | 2.662 | **36.996** | — |
| A | 3.455 | 0.236 | 1.024 | 13.824 | 2.916 | 0.305 | 2.727 | **24.487** | **−12.509（−33.8 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 13.824 | 16.740 | 0.355 | 2.767 | **38.378** | +1.382（+3.7 %） |

**为什么两种分组下模型 B 的名次相反。** 按目标核分组时，整个目标核切片可以跨源神经元
密排：一个 64-bit 字装 10 个 6-bit 延迟，却装 32 个 2-bit 残差，所以残差比 per-synapse
延迟读便宜 3.2 倍（每步 2,048 + 324 字 vs 6,579 字）。按 (源神经元, 目标核) 分组时
字只能在组内打包：每组 k 个值，延迟 `ceil(6k/64)` 为 1–2 字，残差 `ceil(2k/64)` 为
1 字 → 每源神经元 60 vs 54 字，几乎一样；而模型 B 还多读 D（每步 2,916 字）。所以在
第一种分组里模型 B 更便宜，在第二种里反而略贵。

## 通信能量（合并包 —— 仅 2B）

**2B 的合并包与 Study 1、Study 2 不同。** 那两个研究是每 (spike, 目标核) 一个包。
2B 把同一步、同一源核的所有 spike 合并成一个 bitmap 包：每 (步, 源核, 目标核) 一个包。
下面的数字用 2B 的规则；不合并那一列（每 spike 每目标核一个包）只作参考。

**用合并包不会改变 Study 1 或 Study 2 的结论。** 那两个研究保持各自的口径，数字不变。
合并规则只会降低通信项（在 Study 1 里约占总能量的 10 %），所以判据 (a) 的时间状态份额
只可能上升，六个放置下判据 (a) 仍然全部成立；而 Study 2 的负结果 —— 路由器持包不省存储，
净能量 −0.282 µJ，小于能量模型的不确定性 —— 不依赖于包数。所以合并包口径只在 Study 2B
这里报。

comm = hops × 3.5 pJ（Davies et al. 2018，per-tile-hop）。每次推理，µJ：

| | 双层 100 % 合并 | 双层 100 % 不合并 | 单层 90 % 合并 | 单层 90 % 不合并 |
|---|---|---|---|---|
| per-synapse | 2.430 | 4.534 | 2.662 | 4.784 |
| A | 2.449 | 4.559 | 2.727 | 4.716 |
| B 2-bit | 2.469 | 4.394 | 2.767 | 4.775 |
| B 3-bit | 2.443 | 4.416 | 2.683 | 4.637 |

（双层 100 %：50 个目标核；单层 90 %：53 个目标核。即对 per-synapse 来说，
合并包把包数减少 45.8 % / 43.7 %，跳数减少 46.4 % / 44.4 %。）

## 其它检查

**Buffer 峰值（周期级）。** `net_iq/iq_sim`（5 端口 × 16 VC × 8 flit = 每路由器
640 flit，iSLIP，credit），全测试集最忙的 5 个 (样本, 步) 实例，规则 R1（每 spike
每目标核一个包）与 R2（合并包）。每路由器最大占用（flit）：

| | 双层 100 % | 单层 90 % |
|---|---|---|
| per-synapse | 62（9.7 %） | 60（9.4 %） |
| A | 71（11.1 %） | 66（10.3 %） |
| B 2-bit | 67（10.5 %） | 66（10.3 %） |
| B 3-bit | 75（11.7 %） | 64（10.0 %） |

**抖动。** 2B 没有 hold 包，所以步级 hold-slot 仿真的峰值占用为 0、等待为 0：
没有延迟抖动。只有传输时间（周期级，远小于一个时间步）。

## 结论

- **存储**符合预期：A 24,576 bit（−93.75 %），B 2-bit 155,648 bit（−60.4 %），
  B 3-bit 221,184 bit（−43.8 %）。
- **精度代价**，阈值在训练前定为 1.0 点（≥ 89.4240 %）：双层 100 % 下只有
  **B 3-bit** 通过（−0.0731 点）；单层 90 % 下只有 **B 2-bit** 通过（−0.8918 点）。
  A 从不通过。
- 纯核对表（A）的代价是 1.87 / 1.40 点。残差把代价降到约 −0.07 / −0.89 点，
  但单 seed 下 2-bit 与 3-bit 会随放置互换位置。
- **能量**（权重驻留、延迟表与每目标核的窗口副本在 SRAM、每步全扫、每次推理）：
  A 比 per-synapse 便宜 47 % / 46 %（双层 100 % 下 7.99 vs 15.16，单层 90 % 下
  8.29 vs 15.42 µJ）；B 2-bit 便宜 28 % / 27 %（10.85 / 11.21 vs 15.16 / 15.42 µJ）；
  B 3-bit 便宜 21 % / 21 %（11.96 / 12.24 µJ）。
- **通信**用 2B 合并包（比 Study 1 / Study 2 的每 spike 每目标核口径更低）。

## 文件

```
study2b/corepair_layer.py      CorePairRecdel / CorePairResidualRecdel
study2b/corepair_model.py      make_model_class（SNN_corepair / _res / _res3bit）
study2b/placements.py          路径表：placements、权重、Study 1 baseline
study2b/train_s2b.py           训练入口（注册模型类，调用 experiments/train.py）
study2b/eval_cpu.py            CPU 精度（--placement double100|mix90）
study2b/measure_energy.py      延迟能量（--placement）
study2b/measure_comm.py        合并包通信（--placement）
study2b/total_energy.py        全部能量分量与总能量
study2b/target_group_energy.py 每步全扫记账：按目标核分组
study2b/source_group_energy.py 每步全扫记账：按 (源神经元, 目标核) 分组
study2b/buffer_peak.py         周期级 buffer 峰值（--placement）
study2b/sim_jitter.py          步级抖动检查
study2b/net/, study2b/net_iq/, study2b/sim_hold_steps_v3.py
                               两个仿真器的自包含副本
                               （拓扑、IQ 路由、步级 hold 仿真）

placements/placement_k3_double100pct_cap16_retrained.npz
placements/placement_k3_mix90pct_cap16_retrained.npz

results/eval_cpu_double100.json
results/eval_cpu_mix90.json
results/study2b_energy_double100.json
results/study2b_energy_mix90.json
results/study2b_comm_double100.json
results/study2b_comm_mix90.json
results/study2b_total_energy.json
results/study2b_target_group_energy.json
results/study2b_source_group_energy.json
results/study2b_memory_share.json
results/study2b_buffer_peak_double100.json
results/study2b_buffer_peak_mix90.json
results/sim_corepair_jitter.json

study2b/weight/   （双层 100 %：corepair_T100、corepair_res_T100_ste、
                   corepair_res3bit_T100；单层 90 %：mix90_results_modelA、
                   mix90_results_2bits、mix90_results_3bits）
spikes/           spikes_{A_corepair,B_2bit,B_3bit}_T100.npz        （双层 100 %）
                  spikes_{A_corepair,B_2bit,B_3bit}_mix90_T100.npz  （单层 90 %）
```

## 复现（只需 Study 1 + 本仓库）

一切都在本仓库（`placements/`、`study2b/weight/`、`spikes/`）或 Study 1 交付物里
（`training_bundle.zip`、`checkpoints/delay_T100/best.pth`、
`checkpoints/spikes/spikes_delay_T100.npz`）。**不需要 Study 2 的仓库。**
下面的路径假设 Colab 布局：`/content/DelRec`、`/content/Study1_Deliverable_v2`、
`/content/Study2_Deliverable_V2`。

### 1. 环境（同 Study 1）

Colab，Python 3.12 运行时：

```bash
git clone https://github.com/alexmaxad/DelRec.git /content/DelRec
cd /content/DelRec && pip install -r requirements.txt   # numpy 1.26.4, torch 2.5.1, spikingjelly d4fee3a
# Runtime -> Restart session（numpy 的 ABI）
mkdir -p Datasets/SHD && cd Datasets/SHD
wget -q https://zenkelab.org/datasets/shd_train.h5.zip
wget -q https://zenkelab.org/datasets/shd_test.h5.zip
unzip -oq shd_train.h5.zip && unzip -oq shd_test.h5.zip
```

Study 1 的 `training_bundle.zip`（最终的 DelRec 文件，无需打补丁）：

```bash
git clone https://github.com/mengxin330/Study1_Deliverable_V2.git /content/Study1_Deliverable_v2
unzip -q /content/Study1_Deliverable_v2/training_bundle.zip -d /content/bundle
cp /content/bundle/delrec/config_T100.py  /content/DelRec/configs/perf_SHD.py
cp /content/bundle/delrec/loaders_T100.py /content/DelRec/src/delrec/datasets/loaders.py
cp /content/bundle/delrec/utils.py        /content/DelRec/src/delrec/utils.py
cp /content/bundle/delrec/networks_shd.py /content/DelRec/src/delrec/networks_shd.py
```

本仓库：

```bash
git clone https://github.com/mengxin330/Study2_Deliverable_V2.git /content/Study2_Deliverable_V2
```

### 2. 训练（Steps 1–4；三个模型 × 两个放置）

从 `/content/DelRec` 启动。`--seeds 1111 --epochs 10` 是默认值，与
`per_syn_T100_good` 相同。

```bash
cd /content/DelRec
V2=/content/Study2_Deliverable_V2
A=$V2/placements/placement_k3_mix90pct_cap16_retrained.npz
python -u $V2/study2b/train_s2b.py --assign $A --out /content/work/exp/corepair_mix90_T100
python -u $V2/study2b/train_s2b.py --assign $A --residual --residual-bits 2 --out /content/work/exp/corepair_res_mix90_T100
python -u $V2/study2b/train_s2b.py --assign $A --residual --residual-bits 3 --out /content/work/exp/corepair_res3bit_mix90_T100
```

双层 100 % 放置用
`--assign $V2/placements/placement_k3_double100pct_cap16_retrained.npz`，
run 名用 `corepair_T100`、`corepair_res_T100_ste`、`corepair_res3bit_T100`。

评测脚本读取 `study2b/placements.py` 里列出的 checkpoint（`study2b/weight/...`）；
把每个 run 的 `best.pth` 复制到对应路径即可（仓库里提交的权重就是这些 run）。

### 3. 评测与测量

```bash
cd /content/Study2_Deliverable_V2
for P in double100 mix90; do
  python study2b/eval_cpu.py      --delrec /content/DelRec --placement $P
  python study2b/measure_energy.py --delrec /content/DelRec --placement $P
  python study2b/measure_comm.py   --delrec /content/DelRec --placement $P
  python study2b/buffer_peak.py    --delrec /content/DelRec --placement $P
done
python study2b/total_energy.py
python study2b/target_group_energy.py
python study2b/source_group_energy.py
```

输出就是上面列出的 `results/*_<placement>.json`、`results/study2b_total_energy.json`、
`results/study2b_target_group_energy.json` 和
`results/study2b_source_group_energy.json`。逐连接基线是 Study 1 的
`checkpoints/delay_T100/best.pth`；它的 spike 导出是 Study 1 的
`checkpoints/spikes/spikes_delay_T100.npz`（如果 Study 1 目录不是本仓库的兄弟目录，
用 `--study1`）。可选的步级抖动检查按构造没有 hold 包：

```bash
python study2b/sim_jitter.py 20 double100    # -> results/sim_corepair_jitter.json
```

`train_s2b.py --dry` 建好模型、跑一次前向/反向，并打印延迟梯度范数，不训练。
