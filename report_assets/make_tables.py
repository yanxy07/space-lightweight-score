# -*- coding: utf-8 -*-
"""为报告素材生成两张可引用的明细表（避免手抄数字出错）：
   1. validation 上亮度规则的阈值敏感性
   2. 交付权重（seed3）按云量类别 / 真值分档的误差

输出：report_assets/tables/ 下的两个 CSV + 终端打印。
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
MODEL = os.path.join(WS, 'model')
sys.path.insert(0, MODEL)

import dataset as ds        # noqa: E402
import metrics as M         # noqa: E402
import rule_baseline as RB  # noqa: E402

OUT = os.path.join(HERE, 'tables')


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---------- 1. 规则阈值敏感性（在 validation 上；阈值本身在 train 上标定）----------
    hist, valid, ids, y = RB.brightness_pool('validation', None)
    grid = [1000, 1200, 1400, 1500, 1650, 1800, 2000, 2500, 3000, 3500, 4500]
    rows = []
    for t in grid:
        p = RB.rule_pred(hist, valid, t)
        r = M.evaluate(p, y, valid, tag='rule_t%d' % t)
        rows.append({'threshold_DN': t, 'normalized': round(t / ds.DN_SCALE, 4),
                     'mae_pp': round(r['mae_pp'], 2), 'spearman': round(r['spearman'], 3),
                     'rec_top20': round(r['rec_top20'], 4)})
    with open(os.path.join(OUT, 'rule_threshold_sensitivity.csv'), 'w', encoding='utf-8',
              newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('== 规则阈值敏感性（validation 200 张）==')
    for r in rows:
        print('  t=%5d DN (=%.3f)  MAE %6.2f pp  spearman %.3f  top20 %.3f'
              % (r['threshold_DN'], r['normalized'], r['mae_pp'], r['spearman'], r['rec_top20']))
    best = min(rows, key=lambda r: r['mae_pp'])
    print('  validation 上最优 t = %d DN（MAE %.2f pp）；train 标定值是 1650 DN'
          % (best['threshold_DN'], best['mae_pp']))

    # ---------- 2. 交付权重的分项误差 ----------
    va = ds.Split('validation', 96)
    path = os.path.join(MODEL, 'runs', 'validation_pred_seed3_via_predict.csv')
    ids_p, pred = M.load_pred_csv(path)
    assert ids_p == va.ids
    err = pred - va.y

    print('\n== 按源数据云量类别（seed3）==')
    rows2 = []
    for c in sorted(set(va.cloud)):
        k = np.array([x == c for x in va.cloud])
        rows2.append({'dim': 'cloud_class', 'group': c, 'n': int(k.sum()),
                      'mae_pp': round(float(np.abs(err[k]).mean() * 100), 2),
                      'bias': round(float(err[k].mean()), 4)})
        print('  %-12s n=%3d  MAE %6.2f pp  bias %+.3f'
              % (c, k.sum(), np.abs(err[k]).mean() * 100, err[k].mean()))

    print('\n== 按真值分档（seed3）==')
    for lo, hi in [(0, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 0.95), (0.95, 1.01)]:
        k = (va.y >= lo) & (va.y < hi)
        if k.sum():
            rows2.append({'dim': 'true_bin', 'group': '[%.2f,%.2f)' % (lo, hi),
                          'n': int(k.sum()),
                          'mae_pp': round(float(np.abs(err[k]).mean() * 100), 2),
                          'bias': round(float(err[k].mean()), 4)})
            print('  [%.2f,%.2f) n=%3d  MAE %6.2f pp  bias %+.3f'
                  % (lo, hi, k.sum(), np.abs(err[k]).mean() * 100, err[k].mean()))

    with open(os.path.join(OUT, 'seed3_breakdown.csv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dim', 'group', 'n', 'mae_pp', 'bias'])
        w.writeheader()
        w.writerows(rows2)

    r = M.evaluate(pred, va.y, va.valid, va.clear_px, tag='seed3')
    print('\n总体：MAE %.2f pp  RMSE %.2f  spearman %.4f  top20 %.4f  整体偏差 %+0.4f'
          % (r['mae_pp'], r['rmse_pp'], r['spearman'], r['rec_top20'], r['bias']))
    print('\n表已写出 %s' % OUT)


if __name__ == '__main__':
    main()
