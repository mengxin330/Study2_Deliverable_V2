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

**内存占比。** 延迟表占模型总内存（权重 + 延迟）的百分比。权重按每个参数 32 bit
（Study 1 §5.3）：非延迟参数四个模型都是 173,588 个 → 5,554,816 bit。

| 模型 | 权重（bit） | 延迟表（bit） | 总内存（bit） | 延迟占比 |
|---|---|---|---|---|
| per-synapse | 5,554,816 | 393,216 | 5,948,032 | **6.61 %** |
| A | 5,554,816 | 24,576 | 5,579,392 | **0.44 %** |
| B 2-bit | 5,554,816 | 155,648 | 5,710,464 | **2.73 %** |
| B 3-bit | 5,554,816 | 221,184 | 5,776,000 | **3.83 %** |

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

**查表记账。** 延迟表读和 spike 窗口读都按 64-bit 内存字计：一次访问（10 pJ）
读回一个字，一个 (spike, target core) 组需要的值打包进字里。这按老师的 Item 2，
用单层 90 % 放置和合并包。一个核里有 k 个 hidden2 神经元（k = 1–16；单层 90 %
平均 4.74，双层 100 % 平均 5.02）：

- per-synapse 延迟表：每 (spike, target core) 的 k × 6 bit → ceil(6k/64) 字：
  k ≤ 10 为 1 字，k ≥ 11 的核为 2 字 → **每 spike 60 字（单层 90 %）**、
  **每 spike 57 字（双层 100 %）**。
- B 残差：k × 2 bit → 每 (spike, target core) 1 字。
- spike 窗口：k × 1 bit → 每 (spike, target core) 1 字。
- D（A、B）：每合并包一个 6-bit 值 → 每包 1 字（同一步同一源核的 spike 共用 D）。

| | per-synapse | A | B 2-bit | B 3-bit |
|---|---|---|---|---|
| window_read µJ（双层 100 %） | 2.396 | 2.405 | 2.315 | 2.327 |
| table_read µJ（双层 100 %） | 2.678 | **1.280** | **3.604** | **3.601** |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0553 | 0.0787 |
| window_read µJ（单层 90 %） | 2.537 | 2.500 | 2.533 | 2.455 |
| table_read µJ（单层 90 %） | 2.819 | **1.433** | **3.987** | **3.865** |
| 延迟表漏电 µJ | 0.1412 | 0.0089 | 0.0559 | 0.0789 |

**延迟表漏电**只算延迟表本身（`delay_bits × P_LEAK × t_inf`）；下面全能量表的 `leak` 列是
整个 SRAM 的漏电（state + window + delay）。

**全部能量。** 总能量 = synaptic + neuron + state + window_read + table_read +
leak_sram + comm，权重驻留、延迟表在 SRAM —— 与 Study 1 的 `tot_w_res_d_sram`
同一口径。权重漏电单列（不计入总能量）；若权重也在 SRAM，则再加上
`weight_read = SOP × 10 pJ`。

**双层 100 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 2.396 | 2.678 | 0.153 | 2.430 | **12.347** | — | 4.534 | **14.451** | — |
| A | 3.467 | 0.236 | 1.024 | 2.405 | 1.280 | 0.021 | 2.449 | **10.881** | **−1.466（−11.9 %）** | 4.559 | **12.991** | **−1.460（−10.1 %）** |
| B 2-bit | 3.392 | 0.236 | 1.024 | 2.315 | 3.604 | 0.067 | 2.469 | **13.107** | +0.760（+6.2 %） | 4.394 | **15.032** | +0.581（+4.0 %） |
| B 3-bit | 3.397 | 0.236 | 1.024 | 2.327 | 3.601 | 0.090 | 2.443 | **13.118** | +0.771（+6.2 %） | 4.416 | **15.090** | +0.639（+4.4 %） |

**单层 90 % 放置（每次推理，µJ）**

| 模型 | synaptic | neuron | state | window | table | leak（state+window+delay） | comm（合并） | **总能量（合并）** | Δ 相对 per-syn | comm（不合并） | **总能量（不合并）** | Δ 相对 per-syn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 2.537 | 2.819 | 0.153 | 2.662 | **12.861** | — | 4.784 | **14.982** | — |
| A | 3.455 | 0.236 | 1.024 | 2.500 | 1.433 | 0.020 | 2.727 | **11.395** | **−1.466（−11.4 %）** | 4.716 | **13.383** | **−1.599（−10.7 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 2.533 | 3.987 | 0.067 | 2.767 | **14.046** | +1.185（+9.2 %） | 4.775 | **16.054** | +1.072（+7.2 %） |
| B 3-bit | 3.406 | 0.236 | 1.024 | 2.455 | 3.865 | 0.090 | 2.683 | **13.760** | +0.899（+7.0 %） | 4.637 | **15.714** | +0.732（+4.9 %） |

两张表里，合并与不合并之间只有 comm 一项不同；Δ 相对 per-syn 是在同一 comm 口径下
模型总能量减去 per-synapse 总能量。权重漏电单列（不计入总能量）：
双层 100 % 下 1.995 / 2.016 / 1.973 / 1.976 µJ，单层 90 % 下 1.995 / 2.009 / 1.996 /
1.981 µJ，依次对应 per-synapse / A / B 2-bit / B 3-bit。若权重也在 SRAM，则总能量加
`weight_read = SOP × 10 pJ`：双层 100 % 为 50.469 / 49.402 / 50.800 / 50.861 µJ，
单层 90 % 为 50.983 / 49.786 / 52.178 / 51.609 µJ（合并列）。

**老师 Item 2 要的表 —— 单层 90 % 放置、合并包、每次推理 µJ：**

| 模型 | synaptic | neuron | state | window read | table read | leak（state+window+delay） | comm | **total** | 相对 per-synapse |
|---|---|---|---|---|---|---|---|---|---|
| per-synapse | 3.431 | 0.236 | 1.024 | 2.537 | 2.819 | 0.153 | 2.662 | **12.861** | — |
| A | 3.455 | 0.236 | 1.024 | 2.500 | 1.433 | 0.020 | 2.727 | **11.395** | **−1.466（−11.4 %）** |
| B 2-bit | 3.432 | 0.236 | 1.024 | 2.533 | 3.987 | 0.067 | 2.767 | **14.046** | +1.185（+9.2 %） |

权重驻留；权重漏电单列，同上。

其它每推理数字（双层 100 % / 单层 90 %）：rec_ops 1,202,608（两者相同）；
t_inf 30.18 µs（per-synapse）；A 30.49 / 30.39；B 2-bit 29.85 / 30.19；B 3-bit
29.89 / 29.97 µs；窗口槽 L = 64 / 64（per-synapse）、62 / 59（A）、63 / 60
（B 2-bit）、64 / 63（B 3-bit）。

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
- **能量**（权重驻留、延迟表在 SRAM、64-bit 打包字访问、每次推理）：A 比
  per-synapse 便宜约 1.47 µJ（双层 100 % 下 10.88 vs 12.35，单层 90 % 下
  11.40 vs 12.86），因为 D 是每合并包一个 64-bit 字，而不是每个 (spike, target
  core) 组一个字。B 2-bit 比 per-synapse 贵 6.2 % / 9.2 %（13.11 / 14.05 vs
  12.35 / 12.86 µJ）：残差读给每个 (spike, target core) 组加了一个字。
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
```

输出就是上面列出的 `results/*_<placement>.json` 和
`results/study2b_total_energy.json`。逐连接基线是 Study 1 的
`checkpoints/delay_T100/best.pth`；它的 spike 导出是 Study 1 的
`checkpoints/spikes/spikes_delay_T100.npz`（如果 Study 1 目录不是本仓库的兄弟目录，
用 `--study1`）。可选的步级抖动检查按构造没有 hold 包：

```bash
python study2b/sim_jitter.py 20 double100    # -> results/sim_corepair_jitter.json
```

`train_s2b.py --dry` 建好模型、跑一次前向/反向，并打印延迟梯度范数，不训练。
