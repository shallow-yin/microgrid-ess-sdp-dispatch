# -*- coding: utf-8 -*-
"""
数据预处理 模块3：合并统一中间表 model_input_10min.csv 并做物理校验
字段(全年 52560 行, 每行 = 某天某 10 分钟段):
  时间: date, slot(0..143), dt, left_time
  电价: 电价_固定(附件1, 每天重复) / 电价_实时(附件4)
  负载: 负载_kW/kWh(附件2全年) / 负载_单日_kW/kWh(附件1, 每天重复)
  光伏: 光伏实际_kW/kWh(附件2) / 光伏预测_kW/kWh(附件1, 每天重复)
  预报: 预报_0/6/12/18_kWh(附件3, 插值后)
"""
from pathlib import Path

import pandas as pd

BASE = Path(r'C:/Users/24994/Desktop/2026数学建模/2026C题')
OUT = BASE / 'processed'

grid = pd.read_csv(OUT / 'time_10min.csv')
a1 = pd.read_csv(OUT / '附件1_processed.csv')
load = pd.read_csv(OUT / '附件2_负载.csv')
pv = pd.read_csv(OUT / '附件2_光伏实际.csv')
price = pd.read_csv(OUT / '附件4_实时电价.csv')
fc = pd.read_csv(OUT / '附件3_预报10min.csv')

# 附件1(单日) -> 每天重复
a1_sub = (a1[['slot', '电价', '负载_kW', '负载_kWh', '光伏预测_kW', '光伏预测_kWh']]
          .rename(columns={
              '电价': '电价_固定',
              '负载_kW': '负载_单日_kW', '负载_kWh': '负载_单日_kWh',
              '光伏预测_kW': '光伏预测_kW', '光伏预测_kWh': '光伏预测_kWh'}))

m = (grid
     .merge(a1_sub, on='slot', how='left')                                    # 附件1 复制全年
     .merge(load[['date', 'slot', '负载_kW', '负载_kWh']], on=['date', 'slot'], how='left')
     .merge(pv[['date', 'slot', '光伏实际_kW', '光伏实际_kWh']], on=['date', 'slot'], how='left')
     .merge(price[['date', 'slot', '电价']].rename(columns={'电价': '电价_实时'}),
            on=['date', 'slot'], how='left')
     .merge(fc[['date', 'slot', '预报_0_kWh', '预报_6_kWh', '预报_12_kWh', '预报_18_kWh']],
            on=['date', 'slot'], how='left'))

cols = ['date', 'slot', 'dt', 'left_time',
        '电价_固定', '电价_实时',
        '负载_kW', '负载_kWh', '光伏实际_kW', '光伏实际_kWh',
        '负载_单日_kW', '负载_单日_kWh', '光伏预测_kW', '光伏预测_kWh',
        '预报_0_kWh', '预报_6_kWh', '预报_12_kWh', '预报_18_kWh']
m = m[cols]

# ============ 校验 ============
print('总行数:', len(m), ' 应=52560')
assert len(m) == 52560

nan_report = m[cols[4:]].isna().sum()
nan_report = nan_report[nan_report > 0]
print('各数值列 NaN:', nan_report.to_dict() if len(nan_report) else '无')
assert m[cols[4:]].notna().all().all()

print('电价_固定 范围:', round(m['电价_固定'].min(), 4), '~', round(m['电价_固定'].max(), 4))
print('电价_实时 范围:', round(m['电价_实时'].min(), 4), '~', round(m['电价_实时'].max(), 4))
print('负载_kW 范围:', round(m['负载_kW'].min(), 2), '~', round(m['负载_kW'].max(), 2))
print('光伏实际_kW 范围:', round(m['光伏实际_kW'].min(), 2), '~', round(m['光伏实际_kW'].max(), 2))
print('预报_0_kWh 范围:', round(m['预报_0_kWh'].min(), 2), '~', round(m['预报_0_kWh'].max(), 2))

# 物理合理性
assert (m['负载_kW'] > 0).all(), '负载出现非正'
assert (m['光伏实际_kW'] >= 0).all(), '光伏实际出现负值'
assert (m['电价_固定'] > 0).all() and (m['电价_实时'] > 0).all(), '电价出现非正'
assert m.groupby('date')['slot'].nunique().eq(144).all(), '存在不足144段的天'

# 抽查某天
print('\n抽查 2025-01-01 slot=0..2:')
print(m[(m['date'] == '2025-01-01') & (m['slot'] <= 2)]
      [['date', 'slot', 'left_time', '电价_固定', '负载_kWh', '光伏实际_kWh', '预报_0_kWh']]
      .to_string(index=False))

m.to_csv(OUT / 'model_input_10min.csv', index=False, encoding='utf-8-sig')
print('\n完成: model_input_10min.csv')
