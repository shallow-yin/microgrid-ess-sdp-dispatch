# 问题4-2 baseline（波动电价）

问题4-2 的基线方案：问题2 的日前采购 + 日内储能调度框架，电价由附件1 固定分时价
换成附件4 全年实时波动价，其余（三状态条件 DP、双候选、类型切换负荷预测）不变。

## 目录

```
问题4-2baseline/
  run_baseline.py     入口：回测 → 汇总 + 逐日 CSV
  backtest.py         调度主循环 run()（三状态 DP + 双候选 + 因果 ERM + 结算）
  forecast.py         日前负荷/净负荷预测（日电量水平 × 同类型日形状 + 光伏近7日均值）
  dp_model.py         凸分段线性 DP 引擎
  config.py           全部参数（一次冻结）
  data_io.py          读 data/model_input_10min.csv
  data/
    model_input_10min.csv   5 列：date, slot, 电价_实时, 负载_kW, 光伏实际_kW（365×144）
  results/            输出（汇总指标.csv + 逐日运行明细.csv）
```

## 跑法

```powershell
python -X utf8 run_baseline.py                 # 全年 334 天正式回测（约 6 分钟）
python -X utf8 run_baseline.py --days 45       # 快速自检（31 天预热 + 14 天正式）
```

Windows 上 `-X utf8` 只是避免控制台中文乱码；Linux/Mac 可省略。

## 依赖

- Python 3.10+
- numpy、pandas、scikit-learn

```bash
pip install numpy pandas scikit-learn
```

## 数据

- `data/model_input_10min.csv` 是预处理后的表，**UTF-8 BOM 编码**，5 列：
  `date`（2025-01-01~12-31）、`slot`（0~143）、`电价_实时`（附件4，元/kWh）、
  `负载_kW`、`光伏实际_kW`（附件2）。
- 若换数据集：保持同样的列名与顺序、365×144 行即可。

## 预期结果（全年 334 天正式期）

| 项 | 值 |
|---|---|
| 总购电费用 | ≈ 14,149,147 元 |
| 无储能基准 | ≈ 19,561,692 元 |
| 相对基准节省 | ≈ 27.7% |
| 候选0(点预测)/候选1(80%分位) 胜出 | 5 / 329 |
| 年末库存 E_end | ≈ 6,484 kWh |

## 口径说明

- 电价：附件4 实时价，**完美预知**（0:00 直接使用当日/次日真实价，与问题2 把固定价
  当作已知同一处理），因此 14.15M 是下界。
- 结算：计划购电按 c_t、紧急购电按 5c_t（c_t 为实时价）。
- 弃电不退费；1 月为冷启动预热期，不计入结果。
