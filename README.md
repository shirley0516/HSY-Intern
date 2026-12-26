# CMM 动量因子

## 研究目标

验证 CMM 能否用过去收益的可学习权重构造截面 alpha。分数在决策日收盘后生成，越高表示预期收益越高。首次可交易时点是下一交易日收盘。回测使用决策日原始分数，由已有回测框架再滞后一日。本仓库不包含回测代码。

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

$hidden$ 取 GRU 最后一步隐藏状态。$s_{mom}$ 和 $s_{rev}$ 为标量，在过去 $T$ 个交易日内共享。$gate(t)$ 经线性层映射到 $T$ 维后逐维做 sigmoid。

历史每日权重：

$$
\begin{aligned}
w(t)=&\ gate(t)\cdot\sigma(s_{mom}\cdot r(t)+\lambda(t))\\
&-(1-gate(t))\cdot\sigma(s_{rev}\cdot r(t)+\lambda(t))
\end{aligned}
$$

$\sigma$ 是时间维 softmax。生产 alpha 由这 20 个日权重加权得到。训练日志会记录每个 seed 在预测段上的 `mean_w` 与 `mean_abs_w`。

损失函数默认用负 IC。`mse` 按因子和标签的数值计算均方误差。

## 项目结构

| 路径 | 作用 |
| --- | --- |
| `data/data.py` | 读取已有离线库；周频读取日线并构建周 K |
| `dataset/build.py` | 从面板构造每日样本 |
| `training/dataset.py` | 读取样本，按开仓年切分，训练和验证检查 `y` |
| `training/trainer.py` | 训练、加载、独立预测和按年滚动 |
| `models/cmm.py` | CMM 模型 |
| `utils/logger.py` | 日志 |
| `run.py` | 建库、训练、预测入口 |
| `configs/dataset/D{m}.json` | 样本定义 |
| `configs/training/{实验全名}.json` | 训练方案 |
| `handoff/{实验全名}.md` | 实验申请 |

工作目录为项目根目录。依赖见 `requirements.txt`。输入是 `data/` 下已有的通联离线库，不额外下载。原始行情、面板、样本、日志和模型文件不随代码提交。

实验全名形如 `cmm1_D1_T1`。样本写在 `dataset/cmm/D{m}/P1/`，其中 `P1` 覆盖全部年份。训练结果写在 `runs/{实验全名}/P{n}/`，其中 `P{n}` 是滚动训练期。

日线和票池分别位于 `data/LX_STK_BASIC_DAILY/` 与 `data/LX_STK_POOL_BASIC/`。半小时实验读取未压缩目录：

```text
data/LX_STK_BASIC_1MIN/YYYYMMDD/ticker.fth
```

## 特征与样本

1. 三个频率的 $r$ 都是决策日往前 20 个交易日的日收益率。日频取最近 20 根日 K，周频把最近 100 个交易日收成 20 根 5 日 K。半小时每天 8 根，D3 取最近 5 天共 40 根，D4 取最近 3 天共 24 根。
2. 回看天数取特征窗口和收益窗口的较大值：D1 为 20，D2 为 100，D3 与 D4 为 20。
3. 窗口最早一根缺失，或中间连续缺失超过 2 根，当天不用这只股票。只缺 1 根或 2 根时，用前面最近一根完整 K 线补上。
4. 五个价格列除以决策日复权收盘价，换手率保持原值。
5. 日频和周频按滚动期估计冻结统计量，截止日是该期验证段的第一个决策日，只用这天之前的样本。半小时按当天截面处理。
6. 标签是 T+1 收到 T+11 收的后复权收益，再做行业和对数流通市值中性化与截面标准化。未来价格未知时 `y` 保持空值。

建库和训练走每日样本；独立预测用截至决策日的行情重算特征，并恢复 checkpoint 中的预处理参数。

```text
dataset/cmm/D{m}/P1/samples/{YYYYMMDD}.parquet
```

票池使用决策日的 `advanceWholeMarketNew`。预测股票只要求当日在池、开市、决策日收盘价有效，并且特征窗口通过检查。训练和验证还要求最终 `y` 为有限值。

## 运行

```bash
python -m pip install -r requirements.txt
python -B run.py build --dataset 1
python -B run.py build --dataset 2
python -B run.py build --dataset 3
python -B run.py build --dataset 4
python -B run.py train --experiment cmm1_D1_T1
python -B run.py train --experiment cmm1_D2_T2
python -B run.py train --experiment cmm1_D3_T3
python -B run.py train --experiment cmm1_D4_T4
python -B run.py predict --experiment cmm1_D1_T1 --year 2017
python -B run.py replay --experiment cmm1_D1_T1 --year 2017
python -B run.py predict --experiment cmm1_D3_T3 --year 2018
python -B run.py replay --experiment cmm1_D3_T3 --year 2018
```

日频、周频按年滚动，P1 到 P10 的样本外是 2017 到 2026。每期按开仓年划分：此前最多 10 年训练、上一年验证、当年预测。D3 和 D4 的分钟数据从 2016 年开始，样本外从 2018 到 2026，训练开仓年从 2016 年起。

训练和验证必须在本段监督截止日前算出 `y`。卖出日晚于下一段首个决策日的标签从监督集合剔除，日期和特征仍保留。对 T+11 标签，这通常去掉各段末尾 10 个决策日。预测段保留全部候选决策日，打分不读取未来收益。

正式实验使用 10 个 seed：`3407, 0, 42, 1, 2, 1234, 7, 8, 9, 10`。每个 seed 保留自己的目录、权重和预测。集成前检查各 seed 的日期、证券和缺失位置一致，再按交易日和股票等权平均。

## 日志与结果

日志模块是 `utils/logger.py`，格式为 `时间 - 级别 - 模块名 - 正文`，UTF-8 追加写入。

```text
logs/data/{运行日}.log
logs/dataset/cmm/D{m}/P1/{运行日}.log
logs/training/{实验全名}/main.log
logs/training/{实验全名}/seed{seed}.log
```

训练结果：

```text
runs/{实验全名}/
├── training_config.json
├── P1/seed3407/
│   ├── best.pt
│   ├── train_metrics.json
│   └── predict_pred.parquet
├── predict_pred_seed3407.parquet
└── predict_pred.parquet
```

`train_metrics.json` 记录训练标签上的验证/测试 IC、RankIC 和 20 日权重，口径不同于回测框架回传的 `metrics.json`。回测读取决策日宽表 `runs/{实验全名}/predict_pred.parquet`。行索引 `date` 为八位整数，列是通联 `secID`，缺失保留 `NaN`。

查询进度时先看 `logs/training/{实验全名}/main.log` 的完成标记，再按 seed 查看轮次、验证 RankIC 和 20 个日权重。

## 参考文献

【1】Beckmeyer, Heiner & Wiedemann, Timo. (2025). All Days Are Not Created Equal: Understanding Momentum by Learning to Weight Past Returns. Journal of Banking & Finance. 10.1016/j.jbankfin.2025.107565.

【2】杨怡玲、陶文启. (2026). CMM：融合动量与反转的 alpha 因子挖掘模型——量化选股系列之三. 华源证券金工深度报告. 2026-11-10.
