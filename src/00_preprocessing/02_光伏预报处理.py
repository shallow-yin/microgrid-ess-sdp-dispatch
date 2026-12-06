# -*- coding: utf-8 -*-
"""
数据预处理 模块2：附件3 处理
  1. 日期向下填充(合并单元格)
  2. "预报k小时" = 发布时刻 + k 小时 的整点瞬时功率
  3. 线性插值到 10 分钟(发布时刻当前值用预报1小时近似)
  4. 对齐到主时间轴, 生成 4 列预报(预报_0/6/12/18, 单位 kWh)
产出(processed/):
  附件3_预报长表.csv  原始整理(无损, kW)
  附件3_预报10min.csv 对齐主时间轴 4 列(预报 kWh)
"""
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

BASE = Path(r'C:/Users/24994/Desktop/2026数学建模/2026C题')
ATT = BASE / '附件'
OUT = BASE / 'processed'

# ============ 1. 读附件3, 日期向下填充 -> 长表 ============
wb = openpyxl.load_workbook(ATT / '附件3.xlsx', read_only=True)
rows = list(wb['Sheet1'].iter_rows(values_only=True))
wb.close()
data = rows[1:]

recs = []
cur = None
for r in data:
    if r[0] and str(r[0]).strip():
        cur = str(r[0]).strip()
    t = str(r[1]).strip()
    th = int(t.split(':')[0])              # 发布时刻小时 0/6/12/18
    for k in range(1, 25):                 # 预报1小时..24小时
        recs.append((cur, th, k, r[1 + k]))

long = pd.DataFrame(recs, columns=['发布日期', '发布时刻小时', '提前小时', '光伏预报_kW'])
long['发布日期'] = pd.to_datetime(long['发布日期']).dt.date
print('[附件3长表] 行数:', len(long), ' 应=365*4*24=', 365 * 4 * 24)
assert len(long) == 365 * 4 * 24
assert long['光伏预报_kW'].notna().all()
long.to_csv(OUT / '附件3_预报长表.csv', index=False, encoding='utf-8-sig')

# ============ 2. 每个(D,T) 插值到 10 分钟(144点) ============
pts = []
for (d, th), grp in long.groupby(['发布日期', '发布时刻小时']):
    y24 = grp.sort_values('提前小时')['光伏预报_kW'].to_numpy()  # 24 个整点瞬时值
    base = pd.Timestamp(d) + pd.Timedelta(hours=th)               # 发布时刻
    # 整点 0..1440 分钟, 值: [预报1, 预报1, 预报2, ..., 预报24]  (当前时刻用预报1近似)
    x = np.arange(0, 25) * 60
    y = np.concatenate([[y24[0]], y24])
    ti = np.arange(0, 144) * 10                                   # 0..1430 分钟
    yi = np.interp(ti, x, y)
    for i in range(144):
        pts.append((d, th, i, base + pd.Timedelta(minutes=int(ti[i])), yi[i]))

p10 = pd.DataFrame(pts, columns=['发布日期', '发布时刻小时', '相对分钟', '绝对时刻', '光伏预报_kW'])
p10['绝对时刻'] = pd.to_datetime(p10['绝对时刻'])
p10['dtstr'] = p10['绝对时刻'].dt.strftime('%Y-%m-%d %H:%M')
print('[附件3 10min] 行数:', len(p10), ' 应=365*4*144=', 365 * 4 * 144)
assert len(p10) == 365 * 4 * 144

# ============ 3. 对齐主时间轴, 生成 4 列 ============
grid = pd.read_csv(OUT / 'time_10min.csv')
grid['dtstr'] = pd.to_datetime(grid['dt']).dt.strftime('%Y-%m-%d %H:%M')

res = grid.copy()
for th in [0, 6, 12, 18]:
    sub = (p10[p10['发布时刻小时'] == th][['dtstr', '光伏预报_kW']]
           .rename(columns={'光伏预报_kW': f'预报_{th}'}))
    res = res.merge(sub, on='dtstr', how='left')
    miss = res[f'预报_{th}'].isna().sum()
    print(f'  预报_{th}: 边界缺失 {miss} 行 (1.1凌晨/上午无2024-12-31发布数据)')

# 边界缺失(仅集中在 1.1) 用预报_0 同slot填充: 1.1属预热期不报告, 且6/12/18点尚未到
for th in [6, 12, 18]:
    res[f'预报_{th}'] = res[f'预报_{th}'].fillna(res['预报_0'])
assert res[['预报_0', '预报_6', '预报_12', '预报_18']].notna().all().all()

# kW -> kWh
for th in [0, 6, 12, 18]:
    res[f'预报_{th}_kWh'] = res[f'预报_{th}'] / 6.0

out_cols = ['date', 'slot', 'dt', 'left_time',
            '预报_0', '预报_6', '预报_12', '预报_18',
            '预报_0_kWh', '预报_6_kWh', '预报_12_kWh', '预报_18_kWh']
res[out_cols].to_csv(OUT / '附件3_预报10min.csv', index=False, encoding='utf-8-sig')

print('[附件3 10min对齐] 行数:', len(res), ' 输出列:', out_cols)
# 抽查: 1.1 白天预报_0 应有日照, 夜间为0
s = res[res['date'] == '2025-01-01']
print('  2025-01-01 预报_0 中 12:00 slot 的光伏(kW):',
      s[s['left_time'] == '12:00']['预报_0'].values)
print('  2025-01-01 预报_0 中 03:00 slot 的光伏(kW):',
      s[s['left_time'] == '03:00']['预报_0'].values)
print('\n模块2 完成')
