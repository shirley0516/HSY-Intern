# CMM 动量因子

## 模型

动量因子：

$$
\alpha=\sum_{t=1}^{T} w(t)\cdot r(t)
$$

$w(t)$ 是交易日 $t$ 收益率的权重。要求 $\vert w(t)\vert \le 1$，符号可正可负，以同时捕捉动量和反转。

时序提取个股状态：

$$
\begin{aligned}
hidden &= GRU(x)\\
s_{mom} &= Linear_1(hidden)\\
s_{rev} &= Linear_2(hidden)\\
gate(t) &= Sigmoid(Linear_3(hidden))
\end{aligned}
$$

$hidden$ 取 GRU 最后一步隐藏状态。 $s_{mom}$ 和 $sᵣₑᵥ$ 为标量，在过去 $T$ 个交易日内共享。 $gate(t)$ 经线性层映射到 $T$ 维后逐维做 sigmoid。

历史每日权重：

$$
\begin{aligned}
w(t)=&\ gate(t)\cdot\sigma(s_{mom}\cdot r(t)+\lambda(t))\\
&-(1-gate(t))\cdot\sigma(s_{rev}\cdot r(t)+\lambda(t))
\end{aligned}
$$

$\sigma$ 是时间维 softmax，输入是 $s\cdot r(t)+\lambda(t)$。动量头和反转头各自为正且在 $T$ 天上和为 1，因此 $\vert w(t)\vert \le 1$，并且 $\sum_{t=1}^{T}\vert w(t)\vert \le 2$。

$\lambda(t)$ 是时间半衰系数， $t$ 越大 $\lambda(t)$ 越大。

损失函数：默认使用动量因子 $\alpha$ 与中性化并截面标准化后收益标签的 $-IC$（原报告正文写作 MSE、结构图写作 $-IC$；预测与标签同截面标准化时二者等价，代码同时保留 `mse` 选项供对照）。

状态标量与权重设计的作用：

- $gate(t)$ 接近 1 时第一项占优，当天偏向动量。接近 0 时第二项占优，当天偏向反转。 $gate(t)$ 在 0 和 1 之间，因此 $\vert w(t)\vert$ 不超过 1。
- $\vert s_{mom}\vert$ 和 $\vert sᵣₑᵥ\vert$ 越大，权重越稀疏，个别交易日对未来收益率排序的影响越高。
- $s_{mom}$ 和 $sᵣₑᵥ$ 越接近 0，权重越接近时间半衰加权，退化为传统动量因子。
- 权重函数依赖 $r(t)$，使收益率波动更剧烈、信息含量更丰富的交易日获得更大权重关注。

## 面板落盘文件（`dataset/cmm/`）

| 文件 | shape / dtype | 内容 |
|---|---|---|
| `daily.npy` | `(D, S, 6)` `float32` | 后复权日 K 线 `[high, open, low, close, vwap, turnover]`；仅 `tradeStatus == 1` 写入，停牌/未开市位置为 `NaN` |
| `daily_vol.npy` | `(D, S)` `float32` | 后复权成交量 `volumeA`（`tradeStatus == 1`），用于滚动周 K 线加权计算 `vwap` |
| `bar30m.npy` | `(D, 8, S, 6)` `float32` | 由 1 分钟年包聚合的后复权半小时 K 线（`930..1000`、`1001..1030`、...、`1101..1130`、`1300..1330`、...、`1431..1500`），换手按半小时成交量占日实际成交量 `volumeN` 的比例分摊 |
| `ms_valid.npy` | `(D,)` `bool` | 当天分钟线是否可用 |
| `r_cs.npy` | `(D, S)` `float32` | 当日收盘收益率 `closeA / preCloseA - 1`（仅开市股参与统计），全市场截面 MAD 去极值 + 标准化，非开市/缺失填 `0` |
| `y_label.npy` | `(D, S)` `float32` | 未来第 1 至第 11 个交易日的复权收盘收益率；对在池且开市股票做 MAD 去极值、申万一级行业 + 对数流通市值 OLS 中性化，再当天截面标准化（原报告只写「中性化加截面标准化」，没有写行业分类、市值口径，也没有写按天还是整段） |
| `valid_mask.npy` | `(D, S)` `bool` | 当日有效样本掩码（在现成票池中值为 1、当日开市、未来标签及中性化字段完整） |
| `meta.json` | JSON | 日期轴、股票轴、特征名 |

### 特征

1. 三个频率的 $r$ 都是决策日往前 20 个交易日的日收益率，用来算权重。GRU 的输入 $x$：日频取最近 20 根日 K，周频把最近 100 个交易日收成 20 根 5 日 K，半小时取最近 40 根半小时 K。
2. 处理停牌造成的缺口。这一段里最早一根没有数据，或者中间连续缺超过 2 根，当天不用这只股票。只缺 1 根或 2 根时，用前面最近一根完整 K 线的六个字段补上。
3. 量纲调整。三个频率窗口里的高、开、低、收、vwap 都除以决策日的复权收盘价。换手率保持原值。决策日收盘价缺失或不是正数，当天不用这只股票。
4. 去极值。MAD 是相对中位数的绝对偏差再取中位数。D1 日频、D2 周频用 2016 年 1 月 1 日之前的样本，按列截到中位数 ± 7 倍 MAD。D3 半小时在每个交易日、每一列的股票截面上，截到中位数 ± $3 \times 1.4826$ 倍 MAD。分钟数据从 2016 年开始。
5. 标准化。日频和周频用第 4 步截断后的均值和标准差做 z-score，之后整段沿用这组数。半小时按当天截面做 z-score。

## 训练与评估

```bash
python scripts/run.py
```

- **训练**：日频、周频、半小时各训一套。1 层 GRU，hidden 64，dropout 0.1。损失是负 IC，收益带符号，时间半衰不参与学习。每个 batch 是一个交易日，学习率 0.001 且不衰减，梯度按元素裁到 3，最多 30 轮，验证集 RankIC 连续 8 轮没有提高就停。权重是时间维 softmax，门控来自 GRU 最后一步。
- **切分与隔离期**：按年滚动，P1 到 P10 的样本外是 2017 到 2026。每期 10 年训练、1 年验证、下一年测试。相邻两段之间空出 11 个交易日，避免多日标签重叠。冻结统计量的截止日期不能晚于验证段起点。目录里已有结果和当前配置不一致时，不会混用旧因子。
- **多种子完整训练与集成**：T1 是一套模型，里面有六个 seed（`3407, 0, 42, 1, 2, 1234`），不是六个 T。每个 seed 保留自己的目录、checkpoint 和测试因子。集成只按交易日和股票对测试集因子等权平均，不平均模型参数。T2 要等换一套模型配置再加。
- **多卡调度（不使用 DataParallel）**：有 CUDA 时每个 seed 单独一个进程，一张卡同时跑 6 个。多张卡时按卡轮流分配。没有 CUDA 时串行。

```text
dataset/cmm/
  meta.json
  D1.json          日频
  D2.json          周频
  D3.json          半小时
  daily.npy
  daily_vol.npy
  r_cs.npy
  y_label.npy
  valid_mask.npy
  bar30m.npy
  ms_valid.npy
  chunks/
    state.json
    close_adj.npy
    pre_close_adj.npy
    vol_n.npy
    adj_factor.npy
    mcap.npy
    is_open.npy
    industry.npy
  D1/              日频缓存，D2 相同
    {cache_key}/
      x.bin
      stock_idx.npy
      day_offsets.npy
      meta.json
      frozen_stats.npz
  D3/              半小时缓存，没有 frozen_stats.npz
    {cache_key}/
      x.bin
      stock_idx.npy
      day_offsets.npy
      meta.json
model/cmm/
  CMM1_D1_T1.json
  CMM1_D2_T1.json
  CMM1_D3_T1.json
  CMM1_D1_T1/      日频。D2、D3 目录相同，权重文件是 cmm-d2-t1.pt、cmm-d3-t1.pt
    config.json
    P1/ … P10/     P1 是 2017，P10 是 2026
      s3407/       另外五个是 s0、s42、s1、s2、s1234，里面的文件相同
        cmm-d1-t1.pt
        config.json
        train.log
        metrics.json
        test_factors.parquet
result/cmm/
  CMM1_D1_T1/      D2、D3 相同
    factors.parquet
    P1/ … P10/
      ens.parquet
```

## 参考文献

【1】Beckmeyer, Heiner & Wiedemann, Timo. (2025). All Days Are Not Created Equal: Understanding Momentum by Learning to Weight Past Returns. Journal of Banking & Finance. 10.1016/j.jbankfin.2025.107565.

【2】杨怡玲、陶文启. (2026). CMM：融合动量与反转的 alpha 因子挖掘模型——量化选股系列之三. 华源证券金工深度报告. 2026-11-10.
