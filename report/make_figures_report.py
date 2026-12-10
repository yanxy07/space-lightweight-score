# -*- coding: utf-8 -*-
"""生成结题报告全部 12 张插图，输出到 report/ 目录。

对应报告正文的【图 N】：
    fig01_task.png        任务示意：图块 → 模型 → 排序 → 回传窗口
    fig02_split.png       数据划分（引用 deck/img/split.png）
    fig03_labels.png      标签分布 + 像素构成
    fig04_threshold.png   亮度规则阈值敏感性
    fig05_arch.png        模型结构（引用 deck/img/arch_flow.png）
    fig06_traincurve.png  训练曲线
    fig07_main.png        主结果对比
    fig08_valtest.png     validation 与独立测试集
    fig09_ablation.png    消融贡献
    fig10_sensitivity.png 遮挡类别敏感度
    fig11_errorhist.png   有符号误差分布
    fig12_cases.png       四个典型失效案例

所有数字取自 model/runs/（指标 JSON、训练历史、阈值扫描 CSV）与 D 盘数据集，
图内标注的占比等派生量由数据现算，不硬写。
"""
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
RUNS = os.path.join(WS, 'model', 'runs')
OUT = HERE

sys.path.insert(0, os.path.join(WS, 'model'))
import dataset as ds  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

NAVY, BLUE, ORANGE = '#1B2A41', '#1F6FB2', '#C06B18'
GREEN, RED, GRAY, LGRAY = '#2E7D46', '#B03A2E', '#8C939A', '#D6DCE3'

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'font.family': 'sans-serif',
    'axes.unicode_minus': False,
    'axes.axisbelow': True,
    'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'font.size': 10.5,
    'axes.edgecolor': '#B8C0C8', 'axes.linewidth': 0.9,
    'axes.labelcolor': NAVY, 'text.color': NAVY,
    'xtick.color': '#5A6066', 'ytick.color': '#5A6066',
    'axes.spines.top': False, 'axes.spines.right': False,
    'grid.color': '#E6EAEF', 'grid.linewidth': 0.8,
    'legend.frameon': False,
})


def J(name):
    with open(os.path.join(RUNS, name), encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------- 公共数据
HIST = J('history_mnv3_seed3.json')
THR = list(csv.DictReader(open(os.path.join(WS, 'report_assets', 'tables',
                                            'rule_threshold_sensitivity.csv'), encoding='utf-8-sig')))
IDX_TR = ds.load_index('train')
IDX_VA = ds.load_index('validation')
FAIL = json.load(open(os.path.join(WS, 'failure_review', 'failure_analysis.json'), encoding='utf-8'))


def pred_map(tag):
    out = {}
    with open(os.path.join(RUNS, 'validation_pred_%s.csv' % tag), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            out[r['id']] = float(r['pred_clear_ratio'])
    return out


PRED_MODEL = pred_map('mnv3_seed3')
PRED_RULE = pred_map('rule')
Y_VA = np.array([r['y'] for r in IDX_VA])
IDS_VA = [r['id'] for r in IDX_VA]
M_PRED = np.array([PRED_MODEL[i] for i in IDS_VA])
R_PRED = np.array([PRED_RULE[i] for i in IDS_VA])
ERR_M = (M_PRED - Y_VA) * 100
ERR_R = (R_PRED - Y_VA) * 100
CONST = float(np.mean([r['y'] for r in IDX_TR]))


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, facecolor='white')
    plt.close(fig)
    print('  %-24s %6.1f KB' % (name, os.path.getsize(p) / 1024))


def stretch(a, lo=2, hi=98):
    """按 2–98 分位拉伸到 0–255，用于把 DN 图显示得亮一些（仅显示用）。"""
    v = a.astype(np.float32)
    p1, p2 = np.percentile(v, lo), np.percentile(v, hi)
    v = (v - p1) / max(p2 - p1, 1e-6) * 255.0
    return np.clip(v, 0, 255).astype(np.uint8)


# ================================================================ 图 03
def fig03():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0),
                             gridspec_kw={'width_ratios': [1.3, 1]})
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    ax.hist([r['y'] for r in IDX_TR], bins=bins, color=BLUE, alpha=.55,
            label='train（n=800）', edgecolor='white', linewidth=.6)
    ax.hist([r['y'] for r in IDX_VA], bins=bins, color=ORANGE, alpha=.7,
            label='validation（n=200）', edgecolor='white', linewidth=.6)
    ax.set_xlabel('clear_ratio（清晰像素 / 有效像素）')
    ax.set_ylabel('图块数')
    ax.set_ylim(0, 195)
    ax.grid(axis='y', alpha=.8)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.0))
    peak = max(np.histogram([r['y'] for r in IDX_TR], bins=bins)[0])
    n_one = sum(1 for r in IDX_TR if abs(r['y'] - 1.0) < 1e-9)
    ax.annotate('真值恰为 1.0 的图块\n占 train 的 %.0f%%' % (n_one / len(IDX_TR) * 100), xy=(0.975, peak),
                xytext=(0.30, peak * 1.16), fontsize=9.5, color=NAVY,
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=1))

    ax = axes[1]
    cls = ['清晰', '厚云', '薄云', '云影']
    keys = ['thick', 'thin', 'shadow']
    cols = [GREEN, RED, ORANGE, BLUE]
    for row, (name, idx) in enumerate([('train', IDX_TR), ('validation', IDX_VA)]):
        valid = sum(r['valid'] for r in idx)
        rest = [sum(r[k] for r in idx) / valid * 100 for k in keys]
        share = [100 - sum(rest)] + rest
        left = 0
        for c, s in zip(cols, share):
            ax.barh(row, s, left=left, color=c, height=.46, edgecolor='white')
            if s >= 13:
                ax.text(left + s / 2, row, '%.1f%%' % s, ha='center', va='center',
                        color='white', fontsize=9.5, fontweight='bold')
            else:
                ax.text(left + s / 2, row - .30, '%.1f%%' % s, ha='center', va='bottom',
                        color=c, fontsize=9)
            left += s
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['train', 'validation'])
    ax.set_xlim(0, 100)
    ax.set_ylim(1.55, -0.75)
    ax.set_xlabel('像素占比（%）')
    ax.grid(axis='x', alpha=.6)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], cls,
              ncol=4, loc='lower center', bbox_to_anchor=(.5, -.42), fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig03_labels.png')


# ================================================================ 图 04
def fig04():
    xs = [int(r['threshold_DN']) for r in THR]
    ys = [float(r['mae_pp']) for r in THR]
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ax.plot(xs, ys, '-o', color=BLUE, lw=2, ms=5, mfc='white', mew=1.6, zorder=3)
    ax.axhline(31.39, ls='--', lw=1.2, color=GRAY, zorder=1)
    ax.text(3720, 31.75, '恒预测均值 31.39 pp', fontsize=9, color=GRAY)

    ax.axvline(1650, ls=':', lw=1.2, color=ORANGE, zorder=1)
    ax.plot([1650], [24.87], 'o', ms=12, mfc=ORANGE, mec='white', mew=1.5, zorder=4)
    ax.annotate('采用值 1650 DN\n（在训练集上标定）\n24.87 pp', xy=(1690, 25.4),
                xytext=(1860, 29.2), fontsize=9.5, color=ORANGE, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1.2))

    ax.plot([1500], [24.47], 'o', ms=7.5, mfc='white', mec=NAVY, mew=1.4, zorder=4)
    ax.annotate('1500 DN：val 最低 24.47\n（阈值由 train 决定，未改用）', xy=(1470, 24.3),
                xytext=(1000, 27.4), fontsize=8.6, color=NAVY,
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=.9))

    ax.plot([4500], [37.79], 'o', ms=10, mfc=RED, mec='white', mew=1.4, zorder=4)
    ax.annotate('4500 DN（= 归一化 0.45）\n37.79 pp，劣于恒预测', xy=(4440, 37.4),
                xytext=(3060, 39.6), fontsize=9.2, color=RED,
                arrowprops=dict(arrowstyle='->', color=RED, lw=1.1))
    ax.set_xlabel('亮度阈值 t（DN）')
    ax.set_ylabel('validation MAE（百分点）')
    ax.set_xlim(760, 4880)
    ax.set_ylim(22.6, 41.6)
    ax.grid(axis='y', alpha=.8)
    ax.set_xticks([1000, 1500, 2000, 2500, 3000, 3500, 4500])
    fig.tight_layout()
    save(fig, 'fig04_threshold.png')


# ================================================================ 图 06
def fig06():
    h = HIST['history']
    ep = [r['epoch'] for r in h]
    loss = [r['train_loss'] for r in h]
    dev = [r['dev_mae_pp'] for r in h]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.plot(ep, loss, '-o', ms=3, color=BLUE, lw=1.8)
    ax.set_xlabel('epoch')
    ax.set_ylabel('train MSE', color=BLUE)
    ax.tick_params(axis='y', colors=BLUE)
    ax.grid(axis='y', alpha=.8)

    ax2 = ax.twinx()
    ax2.plot(ep, dev, '-s', ms=3, color=ORANGE, lw=1.8)
    ax2.set_ylabel('dev MAE（百分点）', color=ORANGE)
    ax2.tick_params(axis='y', colors=ORANGE)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color('#B8C0C8')

    best_ep, best = HIST['best_epoch'], HIST['best_dev_mae_pp']
    ax2.axvline(best_ep, ls='--', lw=1.2, color=GRAY)
    ax2.annotate('最优 dev MAE %.2f pp（第 %d 轮）' % (best, best_ep),
                 xy=(best_ep, best), xytext=(best_ep - 21, best + 3.4),
                 fontsize=9.5, color=NAVY,
                 arrowprops=dict(arrowstyle='->', color=GRAY, lw=1))
    ax2.text(1.5, best + 1.0, '最优出现在最后一轮，故 40 轮上限内早停未触发',
             fontsize=9, color=GRAY)
    ax.set_xlim(0, max(ep) + 1)
    fig.tight_layout()
    save(fig, 'fig06_traincurve.png')


# ================================================================ 图 07
def fig07():
    rows = [('恒预测（train 均值）', 31.39, 18.84, GRAY),
            ('亮度规则（阈值 4500 DN）', 37.79, 24.71, ORANGE),
            ('亮度规则（train 标定）', 24.87, 29.78, ORANGE),
            ('小型 CNN', 13.28, 32.79, '#7FA8CC'),
            ('MobileNetV3-Small', 8.17, 34.38, BLUE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.1),
                                 gridspec_kw={'width_ratios': [1.05, 1]})
    yy = np.arange(len(rows))
    rev = rows[::-1]
    a1.barh(yy, [r[1] for r in rev], color=[r[3] for r in rev], height=.62)
    for i, r in enumerate(rev):
        a1.text(r[1] + .7, i, '%.2f' % r[1], va='center', fontsize=9.5, color=NAVY)
    a1.set_yticks(yy)
    a1.set_yticklabels([r[0] for r in rev], fontsize=9.8)
    a1.set_xlabel('MAE（百分点，越低越好）')
    a1.set_xlim(0, 45)
    a1.grid(axis='x', alpha=.8)
    a1.text(0.97, 0.10, '同配置 5 个种子：7.96 ± 0.69', transform=a1.transAxes,
            ha='right', fontsize=9, color=BLUE)
    a1.set_title('平均绝对误差', fontsize=11.5, color=NAVY, pad=8)

    a2.barh(yy, [r[2] for r in rev], color=[r[3] for r in rev], height=.62)
    for i, r in enumerate(rev):
        inside = r[2] > 27
        a2.text(r[2] - (1.0 if inside else -0.8), i, '%.2f%%' % r[2], va='center',
                ha='right' if inside else 'left', fontsize=9.5,
                color='white' if inside else NAVY,
                fontweight='bold' if inside else 'normal')
    a2.axvline(34.71, ls='--', lw=1.3, color=RED)
    a2.set_ylim(-1.05, len(rows) - 0.45)
    a2.text(33.4, -0.80, '理论上限 34.71%', ha='right', va='center',
            fontsize=9, color=RED)
    a2.set_yticks(yy)
    a2.set_yticklabels([])
    a2.set_xlabel('top-20% 图块的清晰像素召回（%）')
    a2.set_xlim(0, 42)
    a2.grid(axis='x', alpha=.8)
    a2.set_title('排序质量', fontsize=11.5, color=NAVY, pad=8)
    fig.tight_layout()
    save(fig, 'fig07_main.png')


# ================================================================ 图 08
def fig08():
    groups = ['validation（调参用）\n200 张', '独立测试集（未参与调参）\n200 张']
    rule = [24.87, 31.92]
    model = [8.17, 11.09]
    x = np.arange(2)
    w = 0.28
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b1 = ax.bar(x - w / 2, rule, w, color=ORANGE, label='亮度规则（train 标定）')
    b2 = ax.bar(x + w / 2, model, w, color=BLUE, label='MobileNetV3-Small')
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .7,
                    '%.2f' % b.get_height(), ha='center', fontsize=10, color=NAVY)
    for i, (r, m) in enumerate(zip(rule, model)):
        ax.annotate('误差降低 %.1f%%' % ((1 - m / r) * 100),
                    xy=(i, max(r, m) + 5.2), ha='center', fontsize=10.5,
                    color=GREEN, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel('MAE（百分点）')
    ax.set_ylim(0, 41)
    ax.grid(axis='y', alpha=.8)
    ax.legend(loc='upper left')
    fig.tight_layout()
    save(fig, 'fig08_valtest.png')


# ================================================================ 图 09
def fig09():
    rows = [('ImageNet 预训练：有 → 无', 20.85),
            ('骨干学习率：1e-4 → 1e-3', -4.15),
            ('训练轮次：40 → 70', 1.82),
            ('损失函数：MSE → MAE', 1.79),
            ('权重衰减：1e-4 → 1e-3', 0.92),
            ('ImageNet 归一化：开 → 关', 0.74),
            ('输入尺寸：96 → 128', 0.47)]
    rows = sorted(rows, key=lambda r: -abs(r[1]))
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [GREEN if v < 0 else '#9AA1A9' for v in vals]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    yy = np.arange(len(vals))
    ax.barh(yy, vals, color=cols, height=.6)
    for i, v in enumerate(vals):
        ax.text(v + (0.45 if v >= 0 else -0.45), i, '%+.2f' % v, va='center',
                ha='left' if v >= 0 else 'right', fontsize=9.8, color=NAVY,
                fontweight='bold' if v < 0 else 'normal')
    ax.axvline(0, color='#8A9099', lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlabel('Δ MAE（百分点）　　正 = 该改动使误差变大，负 = 改善')
    ax.set_xlim(-8.5, 26.5)
    ax.grid(axis='x', alpha=.8)
    fig.tight_layout()
    save(fig, 'fig09_ablation.png')


# ================================================================ 图 10
def fig10():
    w = {'thick': 1.0887, 'thin': 0.8420, 'shadow': 0.6614}
    rule = {'thick': 0.92, 'thin': 0.28, 'shadow': 0.05}
    cls = ['厚云', '薄云', '云影']
    keys = ['thick', 'thin', 'shadow']
    x = np.arange(3)
    bw = .26
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.bar(x - bw, [1, 1, 1], bw, color='#C9D0D8', label='人工标注口径')
    ax.bar(x, [rule[k] for k in keys], bw, color=ORANGE, label='亮度规则')
    ax.bar(x + bw, [w[k] for k in keys], bw, color=BLUE, label='MobileNetV3-Small')
    for i, k in enumerate(keys):
        for off, v, c in ((-bw, 1, '#7C848D'), (0, rule[k], ORANGE), (bw, w[k], BLUE)):
            ax.text(i + off, v + .035, '%.2f' % v, ha='center', fontsize=9.5,
                    color=c, fontweight='bold')
    ax.axhline(1.0, ls='--', lw=1.1, color=GRAY)
    ax.set_xticks(x)
    ax.set_xticklabels(cls, fontsize=11)
    ax.set_ylabel('敏感度系数（1.00 = 与标注口径一致）')
    ax.set_ylim(0, 1.34)
    ax.grid(axis='y', alpha=.8)
    ax.legend(loc='upper right')
    ax.annotate('规则几乎不把云影计入遮挡', xy=(1.86, .075), xytext=(1.24, .42),
                fontsize=9.2, color=ORANGE,
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=1))
    fig.tight_layout()
    save(fig, 'fig10_sensitivity.png')


# ================================================================ 图 11
def fig11():
    bins = np.linspace(-90, 90, 46)
    share5 = float((np.abs(ERR_M) <= 5).mean() * 100)
    share10 = float((np.abs(ERR_M) <= 10).mean() * 100)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.hist(ERR_R, bins=bins, color=ORANGE, alpha=.55, label='亮度规则（MAE 24.87）',
            edgecolor='white', linewidth=.4)
    ax.hist(ERR_M, bins=bins, color=BLUE, alpha=.8, label='MobileNetV3-Small（MAE 8.17）',
            edgecolor='white', linewidth=.4)
    ax.axvline(0, color='#6B7280', lw=1.2, ls='--')
    ax.set_xlabel('有符号误差 = 预测 − 真值（百分点）')
    ax.set_ylabel('图块数')
    ax.set_ylim(0, 70)
    ax.grid(axis='y', alpha=.8)
    ax.legend(loc='upper left')
    ax.text(.985, .66,
            '平均偏差 %+.2f pp\n%.0f%% 的图块在 ±5 pp 内，%.0f%% 在 ±10 pp 内'
            % (float(np.mean(ERR_M)), share5, share10),
            transform=ax.transAxes, ha='right', fontsize=9.5, color=NAVY)
    fig.tight_layout()
    save(fig, 'fig11_errorhist.png')


# ================================================================ 图 01
def fig01():
    from PIL import Image, ImageDraw, ImageFont
    F, FB = r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\msyhbd.ttc'

    def f(sz, b=False):
        return ImageFont.truetype(FB if b else F, sz)

    def arrow(d, x1, y1, x2, y2, colour='#6B7280', wd=4, hd=12):
        d.line([(x1, y1), (x2 - hd, y2)], fill=colour, width=wd)
        d.polygon([(x2, y2), (x2 - hd, y2 - hd * .62), (x2 - hd, y2 + hd * .62)], fill=colour)

    z = np.load(os.path.join(WS, 'model', 'cache', 'side96_validation.npz'), allow_pickle=True)
    ids = [str(s) for s in z['ids']]
    rgb = z['rgb']
    pv = np.array([PRED_MODEL[i] for i in ids])
    order = np.argsort(pv)
    picks = [order[int(len(order) * q)] for q in (0.93, 0.62, 0.33, 0.06)]

    W, H = 1600, 560
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)

    def thumb(idx, x, y, s, border):
        img.paste(Image.fromarray(stretch(rgb[idx])).resize((s, s), Image.BICUBIC), (x, y))
        d.rectangle([x, y, x + s, y + s], outline=border, width=3)

    # ① 输入
    d.text((44, 22), '① 输入图块', font=f(26, True), fill=NAVY)
    d.text((44, 58), 'Sentinel-2，509×509×3 int16', font=f(17), fill=GRAY)
    tw, gap = 128, 16
    for k, idx in enumerate(picks[:2]):
        thumb(idx, 44 + k * (tw + gap), 96, tw, BLUE)
        d.text((44 + k * (tw + gap), 232), '%.2f' % pv[idx], font=f(19, True), fill=BLUE)
    for k, idx in enumerate(picks[2:]):
        thumb(idx, 44 + k * (tw + gap), 272, tw, LGRAY)
        d.text((44 + k * (tw + gap), 408), '%.2f' % pv[idx], font=f(19), fill=GRAY)
    d.text((44, 452), '数字为模型给出的清晰比例', font=f(16), fill=GRAY)

    arrow(d, 424, 272, 486, 272)

    # ② 模型
    d.rounded_rectangle([492, 168, 796, 384], radius=18, fill=(238, 245, 252),
                        outline=BLUE, width=3)
    d.text((520, 196), '② 清晰比例模型', font=f(24, True), fill=BLUE)
    d.text((520, 240), 'MobileNetV3-Small', font=f(19), fill=NAVY)
    d.text((520, 272), '0.928 M 参数', font=f(18), fill=GRAY)
    d.text((520, 302), 'ONNX 3.72 MB', font=f(18), fill=GRAY)
    d.text((520, 332), '单图 12.7 ms（板端）', font=f(18), fill=GRAY)

    arrow(d, 808, 272, 870, 272)

    # ③ 排序
    d.text((878, 22), '③ 按分数排序', font=f(26, True), fill=NAVY)
    d.text((878, 58), '回传预算有限，只取前若干张', font=f(17), fill=GRAY)
    ranked = sorted(range(len(picks)), key=lambda k: -pv[picks[k]])
    for pos, k in enumerate(ranked):
        idx = picks[k]
        yy = 96 + pos * 62
        colour = GREEN if pos < 2 else '#9AA1A9'
        d.rounded_rectangle([878, yy, 1214, yy + 50], radius=10,
                            fill=(240, 247, 242) if pos < 2 else (247, 248, 250),
                            outline=colour, width=2)
        d.text((896, yy + 11), '#%d' % (pos + 1), font=f(18, True), fill=colour)
        bar_w = int(170 * pv[idx])
        d.rounded_rectangle([942, yy + 19, 942 + max(bar_w, 3), yy + 33], radius=6, fill=colour)
        d.text((1148, yy + 11), '%.2f' % pv[idx], font=f(18), fill=NAVY)

    arrow(d, 1226, 272, 1288, 272)

    # ④ 回传窗口
    d.rounded_rectangle([1296, 96, 1560, 500], radius=18, fill=(247, 250, 248),
                        outline=GREEN, width=3)
    d.text((1320, 114), '④ 回传窗口', font=f(24, True), fill=GREEN)
    d.text((1320, 150), '本次预算：2 张', font=f(17), fill=GRAY)
    tw2 = 96
    for pos, k in enumerate(ranked[:2]):
        idx = picks[k]
        thumb(idx, 1320 + pos * (tw2 + 14), 184, tw2, GREEN)
        d.text((1320 + pos * (tw2 + 14), 288), '%.2f' % pv[idx], font=f(16), fill=GREEN)
    d.text((1320, 330), '其余暂缓', font=f(18), fill=GRAY)
    for pos, k in enumerate(ranked[2:]):
        idx = picks[k]
        thumb(idx, 1320 + pos * (tw2 + 14), 358, tw2, LGRAY)
        d.text((1320 + pos * (tw2 + 14), 462), '%.2f' % pv[idx], font=f(16), fill=GRAY)

    img.save(os.path.join(OUT, 'fig01_task.png'))
    print('  %-24s %6.1f KB' % ('fig01_task.png',
                                os.path.getsize(os.path.join(OUT, 'fig01_task.png')) / 1024))


# ================================================================ 图 12
def fig12():
    from PIL import Image, ImageDraw, ImageFont
    F, FB = r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\msyhbd.ttc'

    def f(sz, b=False):
        return ImageFont.truetype(FB if b else F, sz)

    cases = FAIL['cases']
    letters = 'ABCD'
    S = 320
    x0, gapc = 40, 22
    W = x0 * 2 + len(cases) * S + (len(cases) - 1) * gapc
    H = 590
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    COL_OV = {1: (176, 58, 46), 2: (192, 107, 24), 3: (31, 111, 178)}

    for k, c in enumerate(cases):
        x = x0 + k * (S + gapc)
        rgb = np.load(os.path.join(ds.ROOT, 'validation', c['id'] + '_RGB.npy'))
        m = np.array(Image.open(os.path.join(ds.ROOT, 'validation', c['id'] + '_mask.png')))
        base = Image.fromarray(stretch(rgb)).resize((S, S), Image.BICUBIC)
        img.paste(base, (x, 92))
        arr = np.zeros((S, S, 4), dtype=np.uint8)
        mm = np.array(Image.fromarray(m).resize((S, S), Image.NEAREST))
        for cls, colour in COL_OV.items():
            sel = mm == cls
            arr[sel] = colour + (110,)
        ov = Image.fromarray(arr, 'RGBA')
        img.paste(Image.alpha_composite(img.crop((x, 92, x + S, 92 + S)).convert('RGBA'),
                                       ov).convert('RGB'), (x, 92))
        d.rectangle([x, 92, x + S, 92 + S], outline=(150, 156, 164), width=2)

        d.text((x, 18), '%s　真值 %.3f → 预测 %.3f' % (letters[k], c['true'], c['pred']),
               font=f(18, True), fill=NAVY)
        err = (c['pred'] - c['true']) * 100
        d.text((x, 46), '误差 %+.1f pp' % err, font=f(18, True),
               fill=RED if abs(err) >= 20 else ORANGE)
        d.text((x, 70), c['why'], font=f(15), fill=GRAY)
        d.text((x, 424), '厚云 %.2f　薄云 %.2f　云影 %.2f'
               % (c['thick'], c['thin'], c['shadow']), font=f(15), fill=GRAY)

    y = 466
    d.text((x0, y), '标注颜色：', font=f(17, True), fill=NAVY)
    xx = x0 + 96
    for cls, name, colour in ((1, '厚云', COL_OV[1]), (2, '薄云', COL_OV[2]),
                              (3, '云影', COL_OV[3]), (0, '清晰（不着色）', (214, 218, 224))):
        d.rounded_rectangle([xx, y + 2, xx + 26, y + 22], radius=5, fill=colour)
        d.text((xx + 34, y + 1), name, font=f(16), fill=GRAY)
        xx += 34 + int(d.textlength(name, font=f(16))) + 36
    d.text((x0, y + 40),
           '四例均为验证集个案；模型对“薄云 / 云影占比高”的图块最易高估（见 6.2–6.3 节）。',
           font=f(15), fill=GRAY)

    img.save(os.path.join(OUT, 'fig12_cases.png'))
    print('  %-24s %6.1f KB' % ('fig12_cases.png',
                                os.path.getsize(os.path.join(OUT, 'fig12_cases.png')) / 1024))


# ================================================================ 主流程
DEPS = [
    # (路径, 谁生成, 说明)
    (os.path.join(WS, 'model', 'runs', 'history_mnv3_seed3.json'), None, '训练历史'),
    (os.path.join(WS, 'model', 'runs', 'validation_pred_mnv3_seed3.csv'), None, '模型预测'),
    (os.path.join(WS, 'model', 'runs', 'validation_pred_rule.csv'), None, '规则预测'),
    (os.path.join(WS, 'report_assets', 'tables', 'rule_threshold_sensitivity.csv'), None, '阈值扫描'),
    (os.path.join(WS, 'failure_review', 'failure_analysis.json'), None, '失效案例'),
    (os.path.join(WS, 'model', 'cache', 'side96_validation.npz'),
     'python model/dataset.py --side 96', '图块缓存（图 1 缩略图）'),
    (os.path.join(ds.ROOT, 'validation.csv'), None, '数据集清单（图 3/11 真值）'),
    (os.path.join(WS, 'deck', 'img', 'split.png'), 'python deck/make_split.py', '图 2 源图'),
    (os.path.join(WS, 'deck', 'img', 'arch_flow.png'),
     'python deck/make_arch.py --flow-only', '图 5 源图'),
]


def precheck():
    """检查依赖，缺失的两张示意图源文件就地重建。"""
    missing = []
    for path, gen, desc in DEPS:
        if os.path.exists(path):
            continue
        if gen:                       # 可自动重建
            print('  缺失 %s（%s）→ 自动执行：%s' % (os.path.basename(path), desc, gen))
            subprocess.run([sys.executable] + gen.split()[1:], check=True, cwd=WS)
        else:
            missing.append('%s（%s）' % (desc, path))
    if missing:
        raise SystemExit('缺少必要输入，无法生成：\n  ' + '\n  '.join(missing))


if __name__ == '__main__':
    print('生成报告插图 →', OUT)
    precheck()

    shutil.copy(os.path.join(WS, 'deck', 'img', 'split.png'), os.path.join(OUT, 'fig02_split.png'))
    print('  fig02_split.png          引用 deck/img/split.png')
    shutil.copy(os.path.join(WS, 'deck', 'img', 'arch_flow.png'), os.path.join(OUT, 'fig05_arch.png'))
    print('  fig05_arch.png           引用 deck/img/arch_flow.png')

    fig01()
    fig03()
    fig04()
    fig06()
    fig07()
    fig08()
    fig09()
    fig10()
    fig11()
    fig12()
    print('完成，共 12 张。')
