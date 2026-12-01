"""绘图：由主表结果生成检测精度—开销权衡图与降噪效果图。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9

ROOT = Path(__file__).resolve().parents[1]       # 代码/ 目录
OUT = ROOT.parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(rel):
    return list(csv.DictReader(open(ROOT / rel, encoding='utf-8-sig')))


def plot_tradeoff():
    """图 3：事件级 F1 vs p50 延迟（对数轴）。"""
    det = {r['method']: r for r in read_csv('results_v2/detection.csv')}
    eff = {r['method']: r for r in read_csv('results_eff/efficiency.csv')}
    name_map = {
        'LSTM-AE（教师）': ('教师 LSTM-AE', '#888780', '^'),
        'LSTM-AE（学生，无蒸馏）': ('学生（无蒸馏）', '#888780', 'v'),
        'LiteAD（双通道蒸馏）': ('LiteAD', '#c53030', 'D'),
        'iForest': ('iForest', '#999999', 'o'),
        'USAD': ('USAD', '#999999', 'o'),
        'TranAD': ('TranAD', '#999999', 'o'),
        'Anomaly Transformer': ('Anomaly Transformer', '#999999', 'o'),
        'OmniAnomaly': ('OmniAnomaly', '#999999', 'o'),
    }
    offsets = {
        'LiteAD（双通道蒸馏）': (8, 4), 'LSTM-AE（教师）': (8, 2),
        'LSTM-AE（学生，无蒸馏）': (8, -13), 'iForest': (-8, -14),
        'USAD': (6, 5), 'TranAD': (6, 5),
        'Anomaly Transformer': (-6, 7), 'OmniAnomaly': (6, -2),
    }
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m, (lab, color, marker) in name_map.items():
        f1 = float(det[m]['event_f1_mean'])
        lat = float(eff[m]['latency_p50_ms'])
        is_key = m in ('LSTM-AE（教师）', 'LSTM-AE（学生，无蒸馏）', 'LiteAD（双通道蒸馏）')
        ax.scatter(lat, f1, s=95 if is_key else 50, color=color, marker=marker,
                   edgecolors='white' if is_key else 'none', linewidths=0.8,
                   zorder=5 if is_key else 3, label=lab if is_key else None)
        ha = 'right' if m in ('iForest', 'Anomaly Transformer') else 'left'
        ax.annotate(lab, (lat, f1), textcoords='offset points', xytext=offsets[m],
                    fontsize=8 if is_key else 7, color=color, ha=ha)
    ax.set_xscale('log')
    ax.set_xlabel('p50 推理延迟 / ms（对数轴，CPU 批大小 1）')
    ax.set_ylabel('事件级 F1（28 台均值）')
    ax.set_ylim(0.10, 0.58)
    ax.grid(alpha=0.3, linestyle=':', which='both')
    ax.legend(loc='upper right', fontsize=8, framealpha=0.92)
    ax.set_title('图 3  检测精度与推理开销的权衡', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig3_tradeoff.png', dpi=220)
    plt.close(fig)


def plot_denoising():
    """图 4：三级降噪的输出告警数（左轴）与 AP（右轴）。"""
    rows = read_csv('results_v2/alert_quality.csv')
    stages = ['仅POT阈值', '+K-of-L过滤', '+同源合并', '+冷却抑制（LiteAD）']
    labels = ['仅阈值', '+K-of-L', '+同源合并', '+冷却\n(LiteAD)']
    d = {r['stage']: r for r in rows if r['method'] == 'LiteAD（双通道蒸馏）'}
    alerts = [float(d[s]['output_alerts_mean']) for s in stages]
    aps = [float(d[s]['AP_mean']) for s in stages]
    x = list(range(4))

    fig, ax1 = plt.subplots(figsize=(6.4, 3.7))
    c1 = ax1.plot(x, alerts, marker='o', color='#2b6cb0', lw=2, label='输出告警数（左轴）')
    ax1.set_ylabel('输出告警数（28 台均值）', color='#2b6cb0')
    ax1.set_ylim(0, 21.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(alpha=0.3, linestyle=':')
    ax2 = ax1.twinx()
    c2 = ax2.plot(x, aps, marker='s', color='#c05621', lw=2, ls='--', label='AP（右轴）')
    ax2.set_ylabel('告警精确率 AP', color='#c05621')
    ax2.set_ylim(0.52, 0.63)
    for xi, (a, p) in enumerate(zip(alerts, aps)):
        ypos = 19.0 if xi == 0 else (15.6 if xi == 1 else 15.2)
        ax1.annotate(f'{a:.1f}  /  {p:.3f}', (xi, ypos), ha='center', va='center', fontsize=8,
                     color='#333333', bbox=dict(boxstyle='round,pad=0.25', fc='white',
                                                ec='#cccccc', alpha=0.9))
    ax1.text(0.01, 0.96, '框内：告警数 / AP', transform=ax1.transAxes,
             fontsize=7.5, color='#555555', va='top')
    ax1.legend(c1 + c2, [l.get_label() for l in c1 + c2], loc='lower left', fontsize=8)
    ax1.set_title('图 4  三级告警降噪的效果（SMD 28 台）', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_denoising.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    plot_tradeoff()
    plot_denoising()
    print('已生成:', OUT / 'fig3_tradeoff.png', OUT / 'fig4_denoising.png')
