# -*- coding: utf-8 -*-
"""生成报告用图表（只用 PIL，不依赖 matplotlib，中文用系统雅黑）。

产出（report_assets/figures/）：
    fig01_metrics_bar.png        主指标对比：MAE 与 top-20% 召回
    fig02_scatter.png            预测 vs 真值散点（规则 / 模型 两栏）
    fig03_error_hist.png         有符号误差分布
    fig04_occlusion_weights.png  各类遮挡的"敏感度"对比（本项目的核心发现）

用法：
    python report_assets/make_figures.py
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
FIG = os.path.join(HERE, 'figures')
RUNS = os.path.join(WS, 'model', 'runs')

sys.path.insert(0, os.path.join(WS, 'model'))
import dataset as ds      # noqa: E402
import metrics as M       # noqa: E402

FONT = None
for cand in (r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf'):
    if os.path.exists(cand):
        FONT = cand
        break

C_BG = (252, 252, 253)
C_AX = (90, 90, 90)
C_GRID = (225, 225, 230)
C_TXT = (40, 40, 45)
C_RULE = (230, 145, 60)
C_MODEL = (56, 120, 200)
C_BASE = (160, 160, 165)
C_REF = (200, 60, 60)


def f(size, bold=False):
    path = FONT
    if bold and FONT and FONT.endswith('msyh.ttc'):
        path = r'C:\Windows\Fonts\msyhbd.ttc'
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def canvas(w, h, title=None, sub=None):
    im = Image.new('RGB', (w, h), C_BG)
    d = ImageDraw.Draw(im)
    if title:
        d.text((40, 24), title, font=f(26, True), fill=C_TXT)
    if sub:
        d.text((40, 62), sub, font=f(15), fill=(110, 110, 118))
    return im, d


def save(im, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    im.save(p)
    print('写出 %s (%dx%d)' % (p, im.size[0], im.size[1]))


# ---------------------------------------------------------------- 数据
def load_metrics():
    """取各方法的指标：恒预测 / 规则 t=4500 / 规则 t=1650 / TinyCNN / MobileNetV3"""
    out = {}
    rb = json.load(open(os.path.join(RUNS, 'rule_baseline_metrics.json'), encoding='utf-8'))
    for r in rb:
        t = r.get('tag', '')
        if not t.startswith('509'):
            continue
        if '恒预测 train 均值' in t:
            out['恒预测（train 均值）'] = r
        elif 't=4500' in t:
            out['亮度规则（阈值 0.45 归一化）'] = r
        elif 'train标定' in t:
            out['亮度规则（阈值 train 标定）'] = r
    for key, fname, label in (('tiny', 'metrics_tiny.json', 'TinyCNN（管线验证用）'),
                              ('mnv3', 'metrics_mnv3_seed3.json', 'MobileNetV3-Small（本项目）')):
        d = json.load(open(os.path.join(RUNS, fname), encoding='utf-8'))
        out[label] = d
    return out


def load_val():
    recs = {r['id']: r for r in ds.load_index('validation')}
    path = os.path.join(RUNS, 'validation_pred_seed3_via_predict.csv')
    with open(path, encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    ids = [r['id'] for r in rows]
    pred = np.array([float(r['pred_clear_ratio']) for r in rows])
    rule = np.array([float(r['pred_rule']) for r in rows])
    true = np.array([recs[i]['y'] for i in ids])
    return pred, rule, true


# ---------------------------------------------------------------- 图 1
def fig01():
    ms = load_metrics()
    names = list(ms.keys())
    mae = [ms[n]['mae_pp'] for n in names]
    rec = [ms[n].get('rec_top20', 0) * 100 for n in names]
    oracle = list(ms.values())[0].get('oracle_top20', 0.347) * 100
    W, H = 1180, 540
    im, d = canvas(W, H, '模型与基线对比（validation 200 张）',
                   'MAE 越低越好；右图红虚线 = 按真值排序的理论上限 %.1f%%（模型已达 %.1f%%）'
                   % (oracle, rec[-1]))
    panels = [(70, 520, '平均绝对误差 MAE（百分点，越低越好）', mae, True),
              (650, 430, 'top-20% 图块的清晰像素召回（%，越高越好）', rec, False)]
    for x0, wide, title, vals, lower_better in panels:
        y0 = 110
        d.text((x0, y0 + 8), title, font=f(17, True), fill=C_TXT)
        top, bottom = y0 + 52, y0 + 360
        vmax = max(vals) * 1.20
        if not lower_better:
            vmax = max(vmax, oracle * 1.12)
        for gi in range(5):
            y = bottom - (bottom - top) * gi / 4
            d.line([(x0, y), (x0 + wide, y)], fill=C_GRID)
            d.text((x0 - 40, y - 8), '%.0f' % (vmax * gi / 4), font=f(12), fill=(130, 130, 138))
        d.line([(x0, bottom), (x0 + wide, bottom)], fill=C_AX)
        gap = (bottom - top) / len(vals)
        bh = gap * 0.50
        for i, (n, v) in enumerate(zip(names, vals)):
            cy = top + gap * (i + 0.5)
            w = (v / vmax) * wide
            if 'MobileNetV3' in n:
                col = C_MODEL
            elif 'TinyCNN' in n:
                col = (120, 170, 200)
            elif '规则' in n:
                col = C_RULE
            else:
                col = C_BASE
            d.rectangle([x0, cy - bh / 2, x0 + w, cy + bh / 2], fill=col)
            d.text((x0, cy - bh / 2 - 21), n, font=f(13), fill=(70, 70, 78))
            unit = ' pp' if lower_better else '%'
            d.text((x0 + w + 8, cy - 8), '%.2f%s' % (v, unit), font=f(14, True), fill=col)
        if not lower_better:
            yr = bottom - (bottom - top) * (oracle / vmax)
            for xx in range(int(x0), int(x0 + wide), 14):
                d.line([(xx, yr), (xx + 7, yr)], fill=C_REF, width=2)
            d.text((x0 + wide - 150, yr - 22), '理论上限 %.1f%%' % oracle,
                   font=f(13, True), fill=C_REF)
    save(im, 'fig01_metrics_bar.png')


# ---------------------------------------------------------------- 图 2
def fig02():
    pred, rule, true = load_val()
    W, H = 1120, 600
    im, d = canvas(W, H, '预测值 vs 人工真值（每个点 = 一张图块）',
                   '点越贴近对角线越准')
    mae_rule = np.abs(rule - true).mean() * 100
    mae_model = np.abs(pred - true).mean() * 100
    panels = [(80, '亮度规则（MAE %.2f pp）' % mae_rule, rule, C_RULE),
              (600, 'MobileNetV3-Small（MAE %.2f pp）' % mae_model, pred, C_MODEL)]
    S = 400
    for x0, title, vals, col in panels:
        y0 = 140
        d.text((x0, y0 - 30), title, font=f(17, True), fill=C_TXT)
        d.rectangle([x0, y0, x0 + S, y0 + S], outline=C_AX)
        for g in range(1, 5):
            xg = x0 + S * g / 5
            d.line([(xg, y0), (xg, y0 + S)], fill=C_GRID)
            d.line([(x0, y0 + S * g / 5), (x0 + S, y0 + S * g / 5)], fill=C_GRID)
        d.line([(x0, y0 + S), (x0 + S, y0)], fill=(150, 150, 155), width=2)   # y=x
        for t, p in zip(true, vals):
            px = x0 + t * S
            py = y0 + S - np.clip(p, 0, 1) * S
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
        for lab, vx in (('真值', 1),):
            d.text((x0 + S - 26, y0 + S + 8), '1.0', font=f(12), fill=(120, 120, 128))
        d.text((x0 + S / 2 - 24, y0 + S + 26), '人工真值 clear_ratio', font=f(13), fill=(90, 90, 98))
        d.text((x0 - 44, y0 + S / 2), '预\n测', font=f(13), fill=(90, 90, 98), align='center')
        d.text((x0 - 34, y0 + S + 4), '0', font=f(12), fill=(120, 120, 128))
        d.text((x0 - 34, y0 - 6), '1', font=f(12), fill=(120, 120, 128))
        mae = np.abs(np.clip(vals, 0, 1) - true).mean() * 100
        d.text((x0 + 6, y0 + 6), 'MAE %.2f pp' % mae, font=f(14, True), fill=col)
    save(im, 'fig02_scatter.png')


# ---------------------------------------------------------------- 图 3
def fig03():
    pred, rule, true = load_val()
    W, H = 1060, 500
    im, d = canvas(W, H, '有符号误差分布（预测 − 真值）',
                   '负 = 低估（清晰比例给少了），正 = 高估；模型高度集中在 0 附近，规则又宽又偏（两侧都有长尾）')
    x0, y0, w, h = 90, 120, 880, 300
    bins = np.arange(-0.65, 0.66, 0.05)
    em = pred - true
    er = rule - true
    hm, _ = np.histogram(em, bins=bins)
    hr, _ = np.histogram(er, bins=bins)
    vmax = max(hm.max(), hr.max()) * 1.12
    for gi in range(1, 5):
        gy = y0 + h - h * gi / 4
        d.line([(x0, gy), (x0 + w, gy)], fill=C_GRID)
        d.text((x0 - 36, gy - 8), '%.0f' % (vmax * gi / 4), font=f(12), fill=(130, 130, 138))
    d.text((x0 - 36, y0 + h - 8), '0', font=f(12), fill=(130, 130, 138))
    d.line([(x0, y0), (x0, y0 + h)], fill=C_AX)
    d.line([(x0, y0 + h), (x0 + w, y0 + h)], fill=C_AX)
    bw = w / (len(bins) - 1)
    for i, (a, b) in enumerate(zip(hr, hm)):
        cx = x0 + bw * i
        hh_r = h * a / vmax
        hh_m = h * b / vmax
        d.rectangle([cx + 1, y0 + h - hh_r, cx + bw / 2 - 1, y0 + h], fill=C_RULE)
        d.rectangle([cx + bw / 2 + 1, y0 + h - hh_m, cx + bw - 1, y0 + h], fill=C_MODEL)
    zero = x0 + w * (0 - bins[0]) / (bins[-1] - bins[0])
    d.line([(zero, y0), (zero, y0 + h)], fill=(120, 120, 130), width=2)
    for tick in (-0.5, -0.25, 0, 0.25, 0.5):
        tx = x0 + w * (tick - bins[0]) / (bins[-1] - bins[0])
        d.line([(tx, y0 + h), (tx, y0 + h + 6)], fill=C_AX)
        d.text((tx - 16, y0 + h + 10), '%+.2f' % tick, font=f(12), fill=(110, 110, 118))
    d.text((x0 + w / 2 - 60, y0 + h + 34), '预测 − 真值', font=f(14), fill=(90, 90, 98))
    d.text((x0, y0 - 30), '图块数', font=f(13), fill=(90, 90, 98))
    # 图例
    lx, ly = x0 + w - 250, y0 + 14
    d.rectangle([lx, ly, lx + 16, ly + 12], fill=C_RULE)
    d.text((lx + 22, ly - 3), '亮度规则', font=f(13), fill=C_TXT)
    d.rectangle([lx + 110, ly, lx + 126, ly + 12], fill=C_MODEL)
    d.text((lx + 132, ly - 3), 'MobileNetV3', font=f(13), fill=C_TXT)
    save(im, 'fig03_error_hist.png')


# ---------------------------------------------------------------- 图 4
def fig04():
    """遮挡类别敏感度：真值口径 1/1/1，模型 (1.09,0.84,0.66)，规则 (0.92,0.28,0.05)"""
    fa = json.load(open(os.path.join(WS, 'failure_review', 'failure_analysis.json'), encoding='utf-8'))
    wm = fa['weights_model']
    # 规则系数从 failure_analysis 终端输出取；这里重新算一遍保证自洽
    rb = json.load(open(os.path.join(RUNS, 'rule_baseline_metrics.json'), encoding='utf-8'))
    recs = {r['id']: r for r in ds.load_index('validation')}
    with open(os.path.join(RUNS, 'validation_pred_seed3_via_predict.csv'), encoding='utf-8', newline='') as fh:
        rows = list(csv.DictReader(fh))
    X = np.array([[recs[r['id']]['thick'], recs[r['id']]['thin'], recs[r['id']]['shadow']] for r in rows]) / 259081.0
    rule_pred = np.array([float(r['pred_rule']) for r in rows])
    wr, *_ = np.linalg.lstsq(X, 1.0 - rule_pred, rcond=None)

    groups = [('人工标注口径', [1.0, 1.0, 1.0], (110, 110, 120)),
              ('亮度规则', list(wr), C_RULE),
              ('MobileNetV3-Small', [wm['thick'], wm['thin'], wm['shadow']], C_MODEL)]
    cats = ['厚云', '薄云', '云影']
    W, H = 1020, 520
    im, d = canvas(W, H, '三类遮挡的"敏感度"：模型是否真的把这类遮挡算进去了',
                   '拟合 预测≈1−a·厚云−b·薄云−c·云影；红实线 = 人工口径基准 1.00，系数 0 = 完全没算进去')
    x0, y0, w, h = 100, 130, 820, 290
    vmax = 1.35
    for gi in range(5):
        y = y0 + h - h / 4 * gi
        d.line([(x0, y), (x0 + w, y)], fill=C_GRID)
        d.text((x0 - 46, y - 8), '%.2f' % (vmax * gi / 4), font=f(12), fill=(130, 130, 138))
    gw = w / len(cats)
    bw = gw / (len(groups) + 0.6)
    for i, cat in enumerate(cats):
        for j, (gname, vals, col) in enumerate(groups):
            v = vals[i]
            bx = x0 + gw * i + bw * (j + 0.4)
            bh = h * v / vmax
            d.rectangle([bx, y0 + h - bh, bx + bw * 0.86, y0 + h], fill=col)
            d.text((bx + 2, y0 + h - bh - 20), '%.2f' % v, font=f(13, True), fill=col)
        d.text((x0 + gw * i + gw / 2 - 16, y0 + h + 12), cat, font=f(16, True), fill=C_TXT)
    y1 = y0 + h - h * 1.0 / vmax
    d.line([(x0, y1), (x0 + w, y1)], fill=C_REF, width=2)
    d.text((x0 + w - 210, y1 - 24), '人工口径基准 = 1.00', font=f(13, True), fill=C_REF)
    lx, ly = x0, y0 + h + 48
    for gname, _, col in groups:
        d.rectangle([lx, ly, lx + 16, ly + 12], fill=col)
        d.text((lx + 22, ly - 3), gname, font=f(13), fill=C_TXT)
        lx += 34 + len(gname) * 15
    save(im, 'fig04_occlusion_weights.png')


if __name__ == '__main__':
    fig01()
    fig02()
    fig03()
    fig04()

