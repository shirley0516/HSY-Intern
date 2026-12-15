# CMM 动量因子

## 模型

动量因子：

\[
\alpha=\sum_{t=1}^{T} w(t)\,r(t)
\]

\(w(t)\) 是交易日 \(t\) 收益率的权重。要求 \(|w(t)|\le 1\)，符号可正可负，以同时捕捉动量和反转。

时序提取个股状态：

\[
\begin{aligned}
hidden &= GRU(x)\\
s_{mom} &= Linear_1(hidden)\\
s_{rev} &= Linear_2(hidden)\\
gate(t) &= Sigmoid(Linear_3(hidden))
\end{aligned}
\]

其中 GRU 无 Attention，且只读取个股量价时间序列 \(x\)，过去 \(T\) 日标准化收益序列 \(r(t)\) 不输入 GRU。\(hidden\) 取 GRU 最后一步隐藏状态：\(s_{mom}\)、\(s_{rev}\) 为标量，在过去 \(T\) 个交易日内共享；\(gate(t)\) 经线性层映射到 \(T\) 维后逐维做 sigmoid。

历史每日权重：

\[
\begin{aligned}
w(t)=&\ gate(t)\cdot\sigma(s_{mom}\cdot r(t)+\lambda(t))\\
&-(1-gate(t))\cdot\sigma(s_{rev}\cdot r(t)+\lambda(t))
\end{aligned}
\]

\(\sigma\) 是时间维 softmax，输入是 \(s\cdot r(t)+\lambda(t)\)。动量头和反转头各自为正且在 \(T\) 天上和为 1，因此 \(|w(t)|\le 1\)，并且 \(\sum_{t=1}^{T}|w(t)|\le 2\)。

\(\lambda(t)\) 是时间半衰系数，\(t\) 越大 \(\lambda(t)\) 越大。

损失函数：默认使用动量因子 \(\alpha\) 与中性化并截面标准化后收益标签的 \(-IC\)（原报告正文写作 MSE、结构图写作 \(-IC\)；预测与标签同截面标准化时二者等价，代码同时保留 `mse` 选项供对照）。

状态标量与权重设计的作用：

- \(gate(t)\) 接近 1 时第一项占优，当天偏向动量；接近 0 时第二项占优，当天偏向反转；\(gate(t)\in(0,1)\) 配合正值权重输出可保证 \(|w(t)|\le 1\)。
- \(|s_{mom}|\)、\(|s_{rev}|\) 越大，权重越稀疏，个别交易日对未来收益率排序的影响越高。
- \(s_{mom}\)、\(s_{rev}\) 越接近 0，权重越接近时间半衰加权，退化为传统动量因子。
- 权重函数依赖 \(r(t)\)，使收益率波动更剧烈、信息含量更丰富的交易日获得更大权重关注。

## 构建 dataset

本实现覆盖原报告中的三个 K 线量价频率：`week`、`day`、`ms`（不含 `l2` / `fund` 数据集、ResNet 前端与下游决策树二阶段加权），全部从同一个离线库目录构建，落盘为内存映射面板 `dataset/`（`float32`），训练时直接读取 `dataset/` 下的面板 `.npy`（不读 `chunks/`），三个频率共用同一份 `r_cs`、`y_label`、`valid_mask`。

### 离线库输入与命令

本地测试与服务器走同一条离线库代码路径，不内置默认库路径，运行时通过 `--offline-root` 传入（内含 `LX_GEN_TIME_TRADEDAY`、`LX_STK_BASIC_DAILY`、`LX_STK_POOL_BASIC`、`LX_STK_INFO_INDUSTRY` 和 `LX_STK_BASIC_1MIN_年份.tar.gz`）：

```bash
python scripts/build_dataset.py --offline-root /path/to/offline_root --config configs/dataset_d1.json
```

只建日频和周频时可以不聚合 1 分钟年包，此时仍会写出全 `False` 的 `ms_valid.npy`。

### 面板落盘文件（`dataset/`）

| 文件 | shape / dtype | 内容 |
|---|---|---|
| `daily.npy` | `(D, S, 6)` `float32` | 后复权日 K 线 `[high, open, low, close, vwap, turnover]`；仅 `tradeStatus == 1` 写入，停牌/未开市位置为 `NaN` |
| `daily_vol.npy` | `(D, S)` `float32` | 后复权成交量 `volumeA`（`tradeStatus == 1`），用于滚动周 K 线加权计算 `vwap` |
| `bar30m.npy` | `(D, 8, S, 6)` `float32` | 由 1 分钟年包聚合的后复权半小时 K 线（`930..1000`、`1001..1030`、...、`1101..1130`、`1300..1330`、...、`1431..1500`），换手按半小时成交量占日实际成交量 `volumeN` 的比例分摊（不聚合分钟数据时不生成） |
| `ms_valid.npy` | `(D,)` `bool` | 当天是否有有效半小时 K 线（1 分钟年包覆盖区间内为 `True`，不聚合分钟数据时全为 `False`） |
| `r_cs.npy` | `(D, S)` `float32` | 当日收盘收益率 `closeA / preCloseA - 1`（仅开市股参与统计），全市场截面 MAD 去极值 + 标准化，非开市/缺失填 `0` |
| `y_label.npy` | `(D, S)` `float32` | 未来第 1 至第 11 个交易日的复权收盘收益率；对在池且开市股票做 MAD 去极值、申万一级行业 + 对数流通市值 OLS 中性化，再截面标准化（原报告只写「中性化加截面标准化」，同系列报告用中信一级行业与市值，当前按离线库字段落地） |
| `valid_mask.npy` | `(D, S)` `bool` | 当日有效样本掩码（在现成票池中值为 1、当日开市、未来标签及中性化字段完整） |
| `meta.json` / `config.json` | JSON | 日期轴、股票轴、特征名与构建配置 |

### 特征缺失处理、预处理与按频率缓存（`CMMPanelDataset`）

\(T\) 为收益率权重窗口交易日数（默认 `20`，与原报告图 7 回看 20 日一致；原报告正文记为符号 \(T\)、\(N\) 而未固定训练超参），\(L\) 为 GRU 输入 K 线根数（独立可配，默认 `day=20`、`week=20`（每根聚合 5 个交易日）、`ms=40`（5 个交易日 × 8 根半小时线）），\(F=6\)。

对 GRU 输入窗口 `x`（在按频率聚合之后、价格归一化之前）按每只股票执行缺失处理：
- **最老一根（索引 `0`）任一特征缺失**：直接丢弃该股票当天样本，禁止用后面的值回填。
- **其后连续缺失段长度不超过容忍根数（默认 2）**：六列一起从最近一根完整 bar 前向填充。
- **任意一段连续缺失长于这个容忍**：直接丢弃该股票当天样本；`x`、`r`、`y` 同步过滤。容忍变大时保留更多样本，也会填进更多重复的滞后 K 线；设为 0 时，窗口里任一根缺失都会丢掉该股票。
- **归一化与去极值标准化**：5 个价格列除以窗口末有效收盘价再减 1，换手率默认先取对数；归一化后若个别股票出现非有限值（如异常收盘价或负换手）仅丢弃该股票样本。标准化有两种，都保留缺失、不填 0；若标准化后仍有非有限值，当天的特征缓存会报错停掉：
  - **2016 年前冻结**（`configs/model_t1.json` 的日频、周频默认）：只用 2016 年 1 月 1 日之前的样本，按列估计中位数、原始 MAD（默认 7 倍，MAD 过小的列不截断）以及截断后的均值和标准差，之后整张面板共用。这样保留跨市场环境的纵向幅度，又不会用到 2016 年之后的样本。统计量写在缓存目录的 `frozen_stats.npz`。半小时线从 2016 年才有，训练这个频率时改为当日截面标准化，或把冻结截止日期移到已有样本之后。
  - **当日截面**（不读 JSON 时的默认）：每个交易日单独做 MAD 或分位数去极值，再做 z-score。

上述处理按频率把 `x` 按天拼进 `dataset/cache/{cache_key}/`（`x.bin`、`stock_idx.npy`、`day_offsets.npy`、`meta.json`；冻结统计量另有 `frozen_stats.npz`）。读取用内存映射，缓存目录可以改到别处，写入带文件锁。缓存目录名由频率、K 线根数、周线每根包含的交易日数、连续缺失容忍、预处理方式及其参数，以及数据版本（含面板规模和日期范围）决定。多个 seed 和所有 epoch 读同一份缓存；`r`、`y` 仍按缓存里的股票行号从 `r_cs.npy`、`y_label.npy` 实时切片。

| 字段 | shape | 内容 |
|---|---|---|
| `stock` | `(N,)` | 过滤后保留的股票代码。`x`、`r`、`y` 的行与它对齐 |
| `x` | `(N, L, 6)` | 从频率缓存读取的预处理后时序 K 线特征，输入 GRU |
| `r` | `(N, T)` | 按缓存股票行号从 `r_cs.npy` 切出的过去 \(T\) 个交易日全市场截面标准化收盘收益率，不输入 GRU，仅用于权重计算与加权求和 |
| `lam` | `(T,)` | 时间半衰系数 \(\lambda(t)=\ln 2\cdot(t-1)/H\)（默认 \(H=10\)），\(t\) 越大越靠近当日，所有股票共用 |
| `y` | `(N,)` | 按缓存股票行号从 `y_label.npy` 切出的未来收益标签（中性化并截面标准化） |

## 训练与评估

### 1. 单次时间切分训练（`scripts/run_train.py`）

```bash
# 日频 / 周频
python scripts/run_train.py --config configs/model_t1.json --freq day
python scripts/run_train.py --config configs/model_t1.json --freq week

# 半小时频。分钟数据从 2016 年起，特征要改成当日截面标准化
python scripts/run_train.py --config configs/model_t1.json --freq ms --x-preprocess cross_section
```

### 2. 按年滚动训练（`scripts/run_rolling.py`）

```bash
# 11 年滚动窗口（前 10 年训练 / 第 11 年验证 / 次年样本外），支持安全断点续跑与多卡并发
python scripts/run_rolling.py --config configs/model_t1.json --freq day --years 2017:2026 --seeds 3407 0 42
```

- **`configs/model_t1.json`**：日频和周频用 2016 年前冻结的特征统计量，换手率取对数，损失是负 IC，收益带符号，时间半衰不参与学习。优化按每个交易日更新一次，学习率 0.001 且不衰减，梯度按元素裁到 3，权重衰减为 0，最多 30 轮，验证集 RankIC 连续 8 轮没有提高就停。权重是时间维 softmax，门控来自 GRU 最后一步。不读这份配置时，特征按当日截面标准化，避免半小时数据或从 2016 年才有的序列误用 2016 年 1 月 1 日这个截止日期。
- **切分与隔离期**：单次训练按交易日顺序切成训练、验证、测试（6:2:2）；按年滚动则是 10 年训练、1 年验证、下一年测试。相邻两段之间空出 11 个交易日，避免多日标签重叠。滚动还会检查冻结统计量的截止日期不晚于验证段起点；目录里已有结果和当前配置不一致时，需明确要求覆盖才会重训。
- **多种子完整训练与集成**：默认六个 seed（`3407, 0, 42, 1, 2, 1234`）。每个 seed 保留自己的目录、checkpoint 和测试因子。集成只按交易日和股票对测试集因子等权平均，不平均模型参数。
- **多卡调度（不使用 DataParallel）**：有 CUDA 时按卡分进程，默认每张卡同时 1 个进程；每卡 2 个进程时，6 个 seed 可以一次跑完。没有 CUDA 时串行。
- **输出目录与产物**：
  - 单 seed：`outputs/{freq}/cmm-d{x}-t{y}_s{seed}_{YYYYMMDD_HHMMSS}/`（含 `cmm-d{x}-t{y}.pt`、`config.json`、`train.log`、`metrics.json`、`test_factors.parquet`）
  - 集成：`outputs/{freq}/cmm-d{x}-t{y}_ens_{YYYYMMDD_HHMMSS}/`（含 `config.json`、`ensemble.log`、`metrics.json`、`test_factors.parquet`）
  - 按年滚动：`outputs_rolling/{freq}/`（含 `rolling_config.json`、`y{year}_s{seed}/`、`y{year}_ens.parquet`、`rolling_factors.parquet`）
  - 配置文件记下实际输出目录和实际切分区间，不把目录名写回实验名。

## 参考文献

【1】Beckmeyer, Heiner & Wiedemann, Timo. (2025). All Days Are Not Created Equal: Understanding Momentum by Learning to Weight Past Returns. Journal of Banking & Finance. 10.1016/j.jbankfin.2025.107565.

【2】陶文启. (2026). 基于 CMM 网络的动量因子挖掘模型. 华源证券金融工程与 FOF 团队路演材料. 2026-10-28.

【3】杨怡玲、陶文启. (2026). CMM：融合动量与反转的 alpha 因子挖掘模型——量化选股系列之三. 华源证券金工深度报告. 2026-11-10.
