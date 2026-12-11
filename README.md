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

其中 \(s_{mom}\)、\(s_{rev}\) 为标量，在过去 \(T\) 个交易日内共享；\(gate(t)\in(0,1)\) 为逐日门控概率。当 `hidden` 取 GRU 末步隐藏状态时，\(Linear_3\) 输出维度为 \(T\)；若输入按日对齐且长度等于 \(T\)，也可由各时间步隐藏状态分别映射得到 \(gate(t)\)。

历史每日权重：

\[
\begin{aligned}
w(t)=&\ gate(t)\cdot\sigma(s_{mom}\cdot r(t)+\lambda(t))\\
&-(1-gate(t))\cdot\sigma(s_{rev}\cdot r(t)+\lambda(t))
\end{aligned}
\]

\(\sigma\) 为 softmax，输入是 \(s\cdot r(t)+\lambda(t)\)。

\(\lambda(t)\) 是时间半衰系数，\(t\) 越大 \(\lambda(t)\) 越大。

损失函数：动量因子 \(\alpha\) 与标签的 \(-IC\)。

状态标量的作用：

- \(gate(t)\) 接近 1 时第一项占优，当天偏向动量；接近 0 时第二项占优，当天偏向反转；\(gate(t)\in(0,1)\) 配合正值权重输出可保证 \(|w(t)|\le 1\)。
- \(|s_{mom}|\)、\(|s_{rev}|\) 越大，权重越稀疏，个别交易日对未来收益率排序的影响越高。
- \(s_{mom}\)、\(s_{rev}\) 越接近 0，权重越接近时间半衰加权，退化为传统动量因子。

## 构建 dataset

本实现支持三个量价频率：`week`、`day`、`ms`，全部从同一个离线库目录构建，落盘为内存映射面板 `dataset/`（`float32`），训练时直接读取 `dataset/` 下的面板 `.npy`（不读 `chunks/`），三个频率共用同一份 `r_cs`、`y_label`、`valid_mask`。

### 离线库输入与命令

本地测试与服务器走同一条离线库代码路径，不内置默认库路径，运行时通过 `--offline-root` 传入（内含 `LX_GEN_TIME_TRADEDAY`、`LX_STK_BASIC_DAILY`、`LX_STK_POOL_BASIC`、`LX_STK_INFO_INDUSTRY` 和 `LX_STK_BASIC_1MIN_年份.tar.gz`）：

```bash
python scripts/build_dataset.py --offline-root /path/to/offline_root --config configs/dataset_d1.json
```

### 面板落盘文件（`dataset/`）

| 文件 | shape / dtype | 内容 |
|---|---|---|
| `daily.npy` | `(D, S, 6)` `float32` | 后复权日 K 线 `[high, open, low, close, vwap, turnover]`；仅 `tradeStatus == 1` 写入，停牌/未开市位置为 `NaN` |
| `daily_vol.npy` | `(D, S)` `float32` | 后复权成交量 `volumeA`（`tradeStatus == 1`），用于滚动周 K 线加权计算 `vwap` |
| `bar30m.npy` | `(D, 8, S, 6)` `float32` | 由 1 分钟年包聚合的后复权半小时 K 线（`930..1000`、`1001..1030`、...、`1101..1130`、`1300..1330`、...、`1431..1500`），换手按半小时成交量占日实际成交量 `volumeN` 的比例分摊 |
| `ms_valid.npy` | `(D,)` `bool` | 当天是否有有效半小时 K 线（1 分钟年包覆盖区间内为 `True`，避免训练 `ms` 时读到全零窗口） |
| `r_cs.npy` | `(D, S)` `float32` | 当日收盘收益率 `closeA / preCloseA - 1`（仅开市股参与统计），全市场截面 MAD 去极值 + 标准化，非开市/缺失填 `0` |
| `y_label.npy` | `(D, S)` `float32` | 未来 `T+label_start` 至 `T+label_end`（默认 `T+1..T+11`）复权收盘收益率；对在池且开市股票做 MAD 去极值、申万一级行业 + 对数流通市值 OLS 中性化，再截面标准化 |
| `valid_mask.npy` | `(D, S)` `bool` | 当日有效样本掩码（在现成票池中值为 1、当日开市、未来标签及中性化字段完整） |
| `meta.json` / `config.json` | JSON | 日期轴、股票轴、特征名与构建配置 |

### 特征缺失处理与按频率缓存（`CMMPanelDataset`）

\(T\) 为收益率权重窗口交易日数（默认 `20`），\(L\) 为 GRU 输入 K 线根数（默认 `day=20`、`week=20`（每根聚合 5 个交易日）、`ms=40`（5 个交易日 × 8 根半小时线）），\(F=6\)。

对 GRU 输入窗口 `x`（在按频率聚合之后、价格归一化之前）按每只股票执行缺失处理：
- **最老一根（索引 `0`）任一特征缺失**：直接丢弃该股票当天样本，禁止用后面的值回填。
- **其后连续缺失段长度 \(\le\) `feature_nan_tolerance`**：六列一起从最近一根完整 bar 前向填充。
- **任意一段连续缺失长度 \(>\) `feature_nan_tolerance`**：直接丢弃该股票当天样本；`x`、`r`、`y` 同步过滤。
- **填充后的预处理**：对 5 个价格列除以窗口末有效收盘价减 1、对换手率取 `log1p`，再按截面依次做去极值（MAD/分位数）与 z-score 标准化；**标准化之后不再将 `x` 中的 `NaN` 填 0**（若出现非有限值直接报错）。
- **`feature_nan_tolerance` 配置项（默认 `2`）**：该值**变大**时会允许更长的连续缺失段做前向填充（多填、保留更多样本，但也引入更多连续重复的滞后 K 线）；**变小**时会更严格地丢弃含缺失段的股票样本（设为 `0` 时窗口内任意一根缺失都会丢弃）。

上述缺失过滤、归一化与截面标准化完成后，由 `ensure_feature_cache` 按频率将 `x` 按天拼接缓存至 `dataset/cache/{cache_key}/`（`x.bin` 原始 `float32` 拼接数组 + `stock_idx.npy` + `day_offsets.npy` 前缀和偏移 + `meta.json`，通过 `np.memmap` 只读映射，支持 `--cache-dir` 改存路径，并加文件锁防多进程并发重复构建）。缓存键由 `freq`、`L`、`week_bar_days`、`feature_nan_tolerance`、去极值参数（`winsorize_method`、`mad_n`、`quantile_limits`）和 `dataset_version`（连同面板规模与日期范围）唯一确定。六个 seed 和所有 epoch 直接共享读取同一份缓存，不重复计算；`r`、`y` 仍按缓存中的 `stock_idx` 从 `r_cs.npy`、`y_label.npy` 实时切片。

| 字段 | shape | 内容 |
|---|---|---|
| `stock` | `(N,)` | 过滤后保留的股票代码。`x`、`r`、`y` 的行与它对齐 |
| `x` | `(N, L, 6)` | 从频率缓存读取的预处理后时序 K 线特征，输入 GRU |
| `r` | `(N, T)` | 按缓存股票行号从 `r_cs.npy` 切出的过去 \(T\) 个交易日全市场截面标准化收盘收益率，不输入 GRU，仅用于权重计算与加权求和 |
| `lam` | `(T,)` | 时间半衰系数 \(\lambda(t)=\ln 2\cdot(t-1)/H\)（默认 \(H=10\)），\(t\) 越大越靠近当日，所有股票共用 |
| `y` | `(N,)` | 按缓存股票行号从 `y_label.npy` 切出的未来收益标签（中性化并截面标准化） |

## 训练与评估

```bash
python scripts/run_train.py --config configs/model_t1.json --freq day
python scripts/run_train.py --config configs/model_t1.json --freq all
python scripts/run_train.py --config configs/model_t1.json --freq day --jobs-per-gpu 2
```

- **切分与优化**：按交易日顺序切分 train / val / test，相邻切分边界保留 `purge_days`（默认 `11`）个交易日隔离期以防多日标签重叠泄露；按交易日截面组样本并以 `batch_days` 做梯度累积。`configs/model_t1.json` 中 `weight_decay` 和 `grad_clip` 默认均为 `0.0`（保留配置与 `--weight-decay` / `--grad-clip` 开关）。
- **六种子完整训练与集成**：默认完整训练六个 seed（`3407, 0, 42, 1, 2, 1234`），每个 seed 保留独立目录及 checkpoint 与测试因子供单独回测（集成完成后禁止删除单 seed 目录）；集成阶段按 `tradeDate + secID` 对六个 seed 的测试集 `alpha` 等权平均写入 `_ens` 目录，不平均模型参数。
- **多卡调度（不使用 DataParallel）**：4 卡 CUDA 服务器上默认 `jobs_per_gpu=1`（同一时刻每卡 1 个进程，六个种子按 `i % 4` 绑卡分 4+2 两批跑）；将 `jobs_per_gpu` 设为 `2` 时六个进程同时运行（按 `i % 4` 绑卡）；无 CUDA 环境自动串行执行。
- **输出目录与产物**：
  - 单 seed：`outputs/{freq}/cmm-d{x}-t{y}_s{seed}_{YYYYMMDD_HHMMSS}/`（含 `cmm-d{x}-t{y}.pt`、`config.json`、`train.log`、`metrics.json`、`test_factors.parquet`）
  - 集成：`outputs/{freq}/cmm-d{x}-t{y}_ens_{YYYYMMDD_HHMMSS}/`（含 `config.json`、`ensemble.log`、`metrics.json`、`test_factors.parquet`）
  - 每个目录的 `config.json` 顶层记录实际目录 `run_dir`，不将该目录名写回 `train.run_name`。
- 模型默认严格采用上文定义（`gate_mode="last_step"`、`weight_act="softmax"`、`use_abs_return=False`、`learnable_lambda=False`、`loss_type="neg_ic"`），同时通过配置项支持消融对比（`per_step`、`sigmoid`、`|r(t)|`、可学习 \(\lambda\)、`mse`）。
- `cmm/metrics.py` 仅计算训练/验证阶段的截面指标（IC、ICIR、RankIC、RankICIR、胜率及按 lag 统计的权重均值）；完整因子回测交由现成回测框架 `other/backtest`。

## 参考文献

【1】Beckmeyer, Heiner & Wiedemann, Timo. (2025). All Days Are Not Created Equal: Understanding Momentum by Learning to Weight Past Returns. Journal of Banking & Finance. 10.1016/j.jbankfin.2025.107565.

【2】陶文启. (2026). 基于 CMM 网络的动量因子挖掘模型. 华源证券金融工程与 FOF 团队路演材料. 2026-10-28.

【3】杨怡玲、陶文启. (2026). CMM：融合动量与反转的 alpha 因子挖掘模型——量化选股系列之三. 华源证券金工深度报告. 2026-11-10.

## 关键问题（待实验验证 / 尚未实现）

原报告多处实现细节未披露或前后存在差异，当前代码已落定基础工程口径（后复权去量纲、现成票池、滚动 5 日周 K、申万一级 + 流通市值中性化、`purge_days=11` 隔离期、窗口缺失过滤与按频率缓存、六 seed 等权集成），以下问题仍需在服务器上用实盘数据消融或按需补齐：

1. **时序长度 \(L\)、特征提取与 `gate(t)` 形式**：\(T=20\) 时三个频率的默认 \(L\)（`day=20`、`week=20`、`ms=40`）和 `gate_mode`（`last_step` vs `per_step`）均需验证集确定；另外原文在多频量价框架中提到 `week`、`ms` 可先经 ResNet 提取特征向量，当前实现为直接将 6 维 K 线输入 GRU，尚未实现 ResNet 前端。
2. **\(\lambda(t)\) 的具体形式**：默认 \(\lambda(t)=\ln 2\cdot(t-1)/H\)（\(H=10\)），已提供 `--half-life` 与 `--learnable-lambda` 开关，具体半衰期或可学习效果待实验对比。
3. **激活函数 \(\sigma\) 与权重尺度**：公式定义为 `softmax`，但报告图 7 中 20 日权重绝对值均值在 0.21–0.34（总和约 4.8，高于时间维 `softmax` 上界 2）。已提供 `--weight-act softmax|sigmoid` 开关，需实测对比。
4. **损失函数口径**：默认按定义使用 `-IC`，已提供 `--loss-type neg_ic|mse` 与 `--mse-standardize-alpha` 开关，可对比深度报告正文的 MSE 口径。
5. **权重输入 \(r(t)\) vs \(|r(t)|\)**：公式写作 \(s\cdot r(t)+\lambda(t)\)，但正文解释强调收益率绝对值越大信息越丰富。已提供 `--use-abs-return` 开关，需实测对比带符号与取绝对值的效果。
6. **标签窗口与中性化范围**：当前默认 `T+1..T+11` 收盘收益、申万一级行业 + 对数流通市值 OLS 中性化；训练标签窗口是否取 5 日/10 日，以及是否扩展到 10 类风格因子中性化，仍待实验验证。
7. **滚动训练与网络超参数**：当前已实现六 seed 独立训练与测试集 alpha 等权集成，但时间划分仍为单次切分（`train/val/test`）；样本外长周期评估通常需要按时间滚动重训（rolling walk-forward）并在验证集上调优 GRU 层数/隐藏维数/Dropout、`feature_nan_tolerance` 等超参数。
8. **离线库覆盖区间差异**：当前离线库日线与票池起于 2006/2007、止于 20261209，而 1 分钟年包仅覆盖 2016–2026、申万行业表止于 20261117；跨频率对比 `week`/`day`/`ms` 时需注意 `ms` 样本起点更晚（2016 起），需在同测试区间内比较。
