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

损失函数：默认用负 IC，比较动量因子 $\alpha$ 和当天中性化、截面标准化后的收益标签。 `mse` 按两者的数值计算均方误差，因子不再做截面标准化。同一天、同一批股票上把因子和标签都做 z-score 之后，MSE 等于 $2(1-\mathrm{IC})$。

状态标量与权重设计的作用：

- $gate(t)$ 接近 1 时第一项占优，当天偏向动量。接近 0 时第二项占优，当天偏向反转。 $gate(t)$ 在 0 和 1 之间，因此 $\vert w(t)\vert$ 不超过 1。
- $\vert s_{mom}\vert$ 和 $\vert sᵣₑᵥ\vert$ 越大，权重越稀疏，个别交易日对未来收益率排序的影响越高。
- $s_{mom}$ 和 $sᵣₑᵥ$ 越接近 0，两个头的 softmax 都趋近时间半衰。合成权重等于 $(2gate(t)-1)$ 乘上这组半衰权重。
- 权重随 $s\cdot r(t)$ 变化。 $s$ 与 $r(t)$ 同号且 $\vert r(t)\vert$ 较大时，该交易日在对应头里的权重更高。

## 特征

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
- **切分与隔离期**：日频和周频按年滚动，P1 到 P10 的样本外是 2017 到 2026。每期 10 年训练、1 年验证、下一年测试。半小时的分钟数据从 2016 年开始，样本外从 2018（P2）到 2026（P10）：2016 训练、2017 验证、2018 测试，之后训练段用已有的分钟年份，最长 10 年。相邻两段之间空出 11 个交易日，避免多日标签重叠。冻结统计量的截止日期不能晚于验证段起点。
- **多种子完整训练与集成**：T1 用六个 seed（`3407, 0, 42, 1, 2, 1234`）。每个 seed 保留自己的目录、checkpoint 和测试因子。集成按交易日和股票对测试集因子等权平均。
- **多卡调度**：有 CUDA 时每个 seed 单独一个进程，一张卡同时跑 6 个。多张卡时按卡轮流分配。只有 CPU 时按顺序跑。

## 落盘数据

`dataset/cmm/` 是公共行情。D1 日频、D2 周频、D3 半小时各有自己的数据集目录。

- `meta.json`：日期轴、股票轴、日 K 六个字段名、半小时每天 8 根
- `state.json`：行情建到哪一天、哪些股票已经写入。训练不读
- `daily.npy` `(D, S, 6)` float32：后复权日 K，高、开、低、收、vwap、换手率。只写入开市日，其余为 NaN
- `daily_vol.npy` `(D, S)` float32：后复权成交量。收周 K 时给 vwap 做成交量加权
- `bar30m.npy` `(D, 8, S, 6)` float32：后复权半小时 K，字段同日 K。八根为 930–1000、1001–1030、1031–1100、1101–1130、1300–1330、1331–1400、1401–1430、1431–1500。换手按该根成交量占当日未复权成交量的比例，分摊日换手率
- `ms_valid.npy` `(D,)` bool：这一天的半小时线是否达到最少股票数
- `pre_close.npy` `(D, S)` float32：后复权昨收，只在开市日有值，用来算当日收益率
- `mcap.npy` `(D, S)` float32：流通市值，单位元，只在开市日有值。中性化时取对数
- `industry.npy` `(D, S)` int32：申万一级行业代码，0 表示当天没有分类
- `D1.json`：日频的标签区间、中性化、去极值和票池。`D2.json`、`D3.json` 是周频和半小时
- `D1/`：D2、D3 的文件相同。D3 不做冻结去极值，没有 `frozen_stats.npz`
  - `r_cs.npy` `(D, S)` float32：当日收益率 close/pre_close − 1。开市股票按中位数 ± $3 \times 1.4826$ 倍 MAD 去极值，再做截面 z-score，其余填 0。权重用过去 20 天
  - `y_label.npy` `(D, S)` float32：未来第 1 个交易日收盘到第 11 个交易日收盘的收益率。在池且开市的股票上按中位数 ± $3 \times 1.4826$ 倍 MAD 去极值、申万一级行业加对数流通市值的当天 OLS，残差再做当天截面 z-score
  - `valid_mask.npy` `(D, S)` bool：在票池中、开市、未来标签和中性化字段都有数
  - `x.bin` `(行数, L, 6)` float32：GRU 输入。每行是一只股票在一个决策日的窗口。日频 L=20 根日 K，周频 20 根 5 日 K，半小时 L=40。字段同日 K。短缺口已补，五个价格列已除以决策日收盘价，换手率保持原值，并已去极值和标准化
  - `stock_idx.npy` `(行数,)` int32：`x.bin` 每一行在股票轴上的位置
  - `day_offsets.npy` `(D+1,)` int64：每个交易日在 `x.bin` 里的起止行号
  - `frozen_stats.npz`：六个字段在 2016 年前的中位数、MAD、均值、标准差。日频和周频标准化时固定使用
  - `meta.json`：这一套的标签参数，以及 `x.bin` 的形状和预处理参数

`model/cmm/`

- `CMM1_D1_T1.json`：日频网络和训练参数。`CMM1_D2_T1.json`、`CMM1_D3_T1.json` 是周频和半小时
- `CMM1_D1_T1/`：日频训练结果。D2、D3 目录相同
  - `config.json`：这次运行实际用的参数
  - `P1/` … `P10/`：P1 是 2017，P10 是 2026
    - `s3407/`：另有 `s0`、`s42`、`s1`、`s2`、`s1234`
      - `cmm-d1-t1.pt`：验证集 RankIC 最好的那一轮权重。周频、半小时是 `cmm-d2-t1.pt`、`cmm-d3-t1.pt`
      - `config.json`
      - `train.log`
      - `metrics.json`：每轮的训练损失和验证 IC、RankIC
      - `test_factors.parquet`：该 seed 的测试集因子，列是 tradeDate、secID、alpha、y_label

`result/cmm/`

- `CMM1_D1_T1/`：D2、D3 相同
  - `factors.parquet`：本次配置年份范围内各期的集成因子拼在一起。行是交易日，列是股票，值是 alpha
  - `P1/` … `P10/`
    - `ens.parquet`：这一年六个 seed 的测试因子按交易日和股票等权平均后的宽表

## 参考文献

【1】Beckmeyer, Heiner & Wiedemann, Timo. (2025). All Days Are Not Created Equal: Understanding Momentum by Learning to Weight Past Returns. Journal of Banking & Finance. 10.1016/j.jbankfin.2025.107565.

【2】杨怡玲、陶文启. (2026). CMM：融合动量与反转的 alpha 因子挖掘模型——量化选股系列之三. 华源证券金工深度报告. 2026-11-10.
