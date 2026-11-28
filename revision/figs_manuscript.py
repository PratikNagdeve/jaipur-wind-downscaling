"""Manuscript figures (revised version, WIE-26-0353), 600 dpi.

Figures 1, 3, 5, 7 and 8 are drawn here; Figures 2, 4 and 6 are drawn by revision/figs_v2.py
(study, homog, importance), which this script calls. Run from any folder:
    python revision/figs_manuscript.py
"""
import os, sys, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)

# ---------------- Figures 1 and 3 (diagrams)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans']})
INK, INK2 = '#0b0b0b', '#52514e'
FILL = {'data': ('#dbe8f8', '#2a78d6'), 'prep': ('#f1f0ec', '#8a8984'), 'stat': ('#f1f0ec', '#8a8984'), 'ml': ('#e6e2f8', '#6250d6'),
        'dl': ('#d8f0e6', '#1baf7a'), 'prob': ('#fde3d8', '#eb6834'), 'eval': ('#fdf0cc', '#c98500'), 'att': ('#fde3d8', '#eb6834')}


def box(ax, x, y, w, h, text, kind, fs=7.2, bold_first=True):
    f, e = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.012', fc=f, ec=e, lw=1.1))
    lines = text.split('\n')
    if bold_first:
        lh = 0.0128 * fs / 7; nb = len(lines) - 1; block = lh * 1.15 + 0.009 + nb * lh * 1.35
        top = y + h / 2 + block / 2
        ax.text(x + w / 2, top, lines[0], ha='center', va='top', fontsize=fs + 0.6, fontweight='bold', color=INK)
        ax.text(x + w / 2, top - lh * 1.15 - 0.009, '\n'.join(lines[1:]), ha='center', va='top', fontsize=fs, color=INK, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.0, shrinkA=0, shrinkB=0))


# ---------------- workflow
fig = plt.figure(figsize=(7.4, 8.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
rows = [(0.905, 'Data'), (0.735, 'Pre-\nprocessing'), (0.555, 'Design'), (0.355, 'Models'), (0.175, 'Evaluation'), (0.035, 'Analyses')]
for y, lab in rows:
    ax.text(0.035, y + 0.045, lab, ha='center', va='center', fontsize=8, fontweight='bold', color=INK2, rotation=90)
box(ax, 0.08, 0.89, 0.27, 0.095, 'ERA5 global reanalysis\nhourly, 0.25°, 2000–2020\n8 surface variables, nearest point', 'data')
box(ax, 0.375, 0.89, 0.27, 0.095, 'NOAA ISD station VIJP\nJaipur airport, 3-hourly\ndaily mean, ≥ 7 of 8 reports', 'data')
box(ax, 0.67, 0.89, 0.30, 0.095, 'IMDAA regional reanalysis\n12 km, daily 10 m speed\nreference / extra input', 'data')
box(ax, 0.08, 0.715, 0.42, 0.135, 'Daily predictors from hourly ERA5\nOriginal set: daily means of 8 variables\nPhysics-based set: + hourly-mean speed, day/night\nspeed, max & SD of speed, BLH max/min, t2m range,\ndirection, steadiness, day of year (21 variables)', 'prep', fs=6.8)
box(ax, 0.525, 0.715, 0.445, 0.135, 'Homogeneity of the station record\nmonthly log ratio station / ERA5, deseasonalised\nPettitt and SNHT tests → breaks 2005, early 2011\nstation years before 2005 excluded\nregime indicator = 1 from Feb 2011', 'prep', fs=6.8)
box(ax, 0.08, 0.535, 0.89, 0.13, 'Factorial design: {original, physics-based} predictors × {without, with} regime indicator = 4 configurations\nSplit by year: train 2005–2014 (3,114 d) · validation 2015–2017 (1,093 d) · test 2018 – 3 Dec 2020 (1,066 d)\nz-scores from training years · 7-day input window ending on the target day\nEqual budget: 30 random settings per model (validation RMSE), then 10 seeds of the selected setting', 'prep', fs=6.9)
box(ax, 0.08, 0.33, 0.20, 0.155, 'Baselines\nraw ERA5, vector-\nand hourly-mean speed\nlinear correction\nquantile mapping', 'stat', fs=6.8)
box(ax, 0.30, 0.33, 0.18, 0.155, 'Statistical / ML\nmultiple linear\nregression (MLR)\nXGBoost', 'ml', fs=6.8)
box(ax, 0.50, 0.33, 0.22, 0.155, 'Deep learning\nLSTM, BiLSTM,\nattention-BiLSTM\nTCN, attention-TCN\nTransformer encoder', 'dl', fs=6.8)
box(ax, 0.74, 0.33, 0.23, 0.155, 'Probabilistic\nquantile XGBoost\nquantile TCN\nconformal 90% interval\n(final configuration)', 'prob', fs=6.8)
box(ax, 0.08, 0.15, 0.89, 0.13, 'Evaluation on the test period against the station\nRMSE, MAE, bias, R², r, skill score vs raw ERA5 · 30-day moving-block bootstrap CI · Diebold–Mariano tests (Holm)\nCRPS and skill, 90% interval coverage, PIT, Brier score for strong-wind days (> P90 of training years)\nWind-energy measures: SD, P99, Weibull k and c, mean cubed wind speed', 'eval', fs=6.9)
labs = ['Effects of predictors,\nregime and architecture', 'Seasons, years,\nstrong-wind days', 'Predictor\nimportance', 'Probabilistic\nskill', 'Energy-relevant\ndistribution', 'IMDAA and\ncomputing cost']
for i, l in enumerate(labs):
    box(ax, 0.08 + i * 0.1497, 0.02, 0.138, 0.085, l, 'prep', fs=6.5, bold_first=False)
arrow(ax, 0.215, 0.89, 0.215, 0.85); arrow(ax, 0.51, 0.89, 0.62, 0.85)
arrow(ax, 0.82, 0.89, 0.82, 0.85)
arrow(ax, 0.29, 0.715, 0.29, 0.665); arrow(ax, 0.75, 0.715, 0.75, 0.665)
for x in (0.18, 0.39, 0.61, 0.855):
    arrow(ax, x, 0.535, x, 0.485); arrow(ax, x, 0.33, x, 0.28)
arrow(ax, 0.525, 0.15, 0.525, 0.105)
plt.savefig('figures/Figure1_workflow.png', dpi=600); plt.close()

# ---------------- architectures
fig = plt.figure(figsize=(7.4, 5.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 3); ax.set_ylim(0, 2); ax.axis('off')
spec = {
    '(a) LSTM': [('Input: 7 days × F predictors', 'data'), ('Stacked LSTM layers', 'dl'), ('Hidden state of the last day', 'dl'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t', 'att')],
    '(b) Bidirectional LSTM': [('Input: 7 days × F predictors', 'data'), ('Bidirectional LSTM layers', 'dl'), ('Last forward + first backward state', 'dl'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t', 'att')],
    '(c) Attention-based BiLSTM': [('Input: 7 days × F predictors', 'data'), ('Bidirectional LSTM layers', 'dl'), ('Day-wise features h1 … h7', 'dl'), ('Additive attention → context', 'eval'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t', 'att')],
    '(d) TCN': [('Input: 7 days × F predictors', 'data'), ('Residual blocks of causal\ndilated convolutions (1, 2, 4)', 'ml'), ('Feature of the last day', 'ml'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t\n(19 quantiles in quantile TCN)', 'att')],
    '(e) Attention-based TCN': [('Input: 7 days × F predictors', 'data'), ('Residual blocks of causal\ndilated convolutions', 'ml'), ('Day-wise features h1 … h7', 'ml'), ('Additive attention → context', 'eval'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t', 'att')],
    '(f) Transformer encoder': [('Input: 7 days × F predictors', 'data'), ('Linear embedding +\nsinusoidal positional encoding', 'eval'), ('Encoder layers: multi-head\nself-attention + feed-forward', 'eval'), ('Representation of the last day', 'eval'), ('Dense (ReLU) + dropout', 'prep'), ('Output: wind speed on day t', 'att')],
}
for i, (title, items) in enumerate(spec.items()):
    cx, top = (i % 3) + 0.5, 2 - (i // 3) * 1.0
    ax.add_patch(FancyBboxPatch((cx - 0.47, top - 0.97), 0.94, 0.94, boxstyle='round,pad=0,rounding_size=0.02', fc='#fafaf8', ec='#d6d5d0', lw=0.8))
    ax.text(cx, top - 0.065, title, ha='center', va='center', fontsize=8, fontweight='bold', color=INK)
    n = len(items); step = 0.8 / n; h = step * 0.68
    for j, (t, k) in enumerate(items):
        y = top - 0.13 - j * step - h
        f, e = FILL[k]
        ax.add_patch(FancyBboxPatch((cx - 0.38, y), 0.76, h, boxstyle='round,pad=0,rounding_size=0.015', fc=f, ec=e, lw=0.9))
        ax.text(cx, y + h / 2, t, ha='center', va='center', fontsize=6.4, color=INK, linespacing=1.15)
        if j < n - 1:
            arrow(ax, cx, y, cx, y - (step - h))
plt.savefig('figures/Figure3_architectures.png', dpi=600); plt.close()
print('ok')

# ---------------- Figures 5, 7 and 8
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({'font.family': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'grid.color': '#e4e3df', 'grid.linewidth': 0.6})
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; INK2 = '#52514e'; O = 'results/main'

# ---- Fig A: factorial dot plot
T = pd.read_csv(f'{O}/table_factorial.csv')
order = ['MLR', 'XGBoost', 'LSTM', 'BiLSTM', 'Attention-BiLSTM', 'TCN', 'Attention-TCN', 'Transformer']
cfg = [('P0R0', 'Original predictors', 'o'), ('P0R1', 'Original + regime indicator', 's'),
       ('P1R0', 'Physics-based predictors', '^'), ('P1R1', 'Physics-based + regime indicator', 'D')]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(len(order))[::-1]
for j, (c, lab, mk) in enumerate(cfg):
    s = T[T.config == c].set_index('model').reindex(order)
    ax.errorbar(s.RMSE, y + (1.5 - j) * 0.17, xerr=s.RMSE_sd, fmt=mk, ms=6, color=C[j], ecolor=C[j], elinewidth=1, capsize=0,
                mec='white', mew=0.8, label=lab)
for k, lab, ls in [('Raw ERA5 (hourly-mean speed)', 'Raw ERA5, hourly-mean speed', '--'), ('ERA5 hourly-mean speed + linear correction', 'ERA5 + linear correction', ':')]:
    v = T[(T.config == 'Baseline') & (T.model == k)].RMSE.iloc[0]
    ax.axvline(v, color=INK2, lw=1, ls=ls); ax.text(v, len(order) - 0.35, lab, fontsize=7.5, color=INK2, ha='right', rotation=0)
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel('Test RMSE (m s$^{-1}$), mean ± SD over 10 seeds')
ax.grid(axis='x'); ax.legend(loc='lower right', fontsize=7.5, frameon=False)
plt.tight_layout(); plt.savefig('figures/Figure5_factorial.png', dpi=600); plt.close()

# ---- Fig B: probabilistic reliability (PIT + strong-wind reliability)
P = json.load(open(f'{O}/prob_metrics.json')); Z = dict(np.load(f'{O}/prob/quantiles.npz')); obs = Z['obs_test']
thr = json.load(open(f'{O}/meta.json'))['strong_threshold']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for j, name in enumerate(['Quantile XGBoost', 'Quantile TCN']):
    pit = np.load(f'{O}/prob/pit_{name.replace(" ", "_")}.npy')
    h, e = np.histogram(pit, bins=10, range=(0, 1)); w = 0.04
    ax[0].bar(e[:-1] + 0.05 + (j - 0.5) * w, h / len(pit) * 10, width=w - 0.004, color=C[j], label=name)
    pex = np.load(f'{O}/prob/pex_{name.replace(" ", "_")}.npy'); sw = obs > thr
    bins = np.array([0, 0.05, 0.15, 0.3, 0.5, 1.0]); idx = np.digitize(pex, bins) - 1
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 5: xs.append(pex[m].mean()); ys.append(sw[m].mean()); ns.append(m.sum())
    ax[1].plot(xs, ys, marker='os'[j], color=C[j], lw=2, ms=6, mec='white', label=name)
ax[0].axhline(1, color=INK2, lw=1, ls='--'); ax[0].set_xlabel('PIT'); ax[0].set_ylabel('Relative frequency'); ax[0].set_title('(a) PIT histogram, test period', loc='left', fontsize=9)
ax[0].legend(frameon=False, fontsize=7.5)
ax[1].plot([0, 1], [0, 1], color=INK2, lw=1, ls='--'); ax[1].set_xlim(0, 0.8); ax[1].set_ylim(0, 0.8)
ax[1].set_xlabel('Forecast probability of a strong-wind day'); ax[1].set_ylabel('Observed frequency')
ax[1].set_title(f'(b) Reliability, wind > {thr:.2f} m s$^{{-1}}$', loc='left', fontsize=9); ax[1].legend(frameon=False, fontsize=7.5)
for a in ax: a.grid(alpha=1)
plt.tight_layout(); plt.savefig('figures/Figure7_probabilistic.png', dpi=600); plt.close()

# ---- Fig C: distribution / energy
EN = pd.read_csv(f'{O}/table_energy.csv', index_col=0)
rows = [('Station', 'Station', '#0b0b0b', '-'), ('Raw ERA5 (hourly-mean)', 'Raw ERA5', C[1], '--'),
        ('XGBoost deterministic (final)', 'XGBoost, deterministic', C[0], '-'), ('Quantile XGBoost, 50 sampled members', 'Quantile XGBoost, sampled', C[2], '-')]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9)); v = np.linspace(0, 7, 300)
for k, lab, col, ls in rows:
    kk, cc = EN.loc[k, 'weibull_k'], EN.loc[k, 'weibull_c']
    ax[0].plot(v, stats.weibull_min.pdf(v, kk, scale=cc), color=col, ls=ls, lw=2, label=f'{lab} (k={kk:.2f}, c={cc:.2f})')
ax[0].set_xlabel('Daily mean wind speed (m s$^{-1}$)'); ax[0].set_ylabel('Weibull density'); ax[0].legend(frameon=False, fontsize=6.8, loc='upper right'); ax[0].set_ylim(0, 0.62)
ax[0].set_title('(a) Fitted Weibull distributions, test period', loc='left', fontsize=9)
sel = ['Raw ERA5 (vector-mean)', 'Raw ERA5 (hourly-mean)', 'ERA5 + linear correction', 'XGBoost deterministic (original)', 'XGBoost deterministic (final)',
       'TCN deterministic (final)', 'Quantile XGBoost, 50 sampled members', 'Quantile TCN, 50 sampled members']
labs = ['ERA5, vector-mean', 'ERA5, hourly-mean', 'ERA5 + lin. corr.', 'XGBoost (original)', 'XGBoost (final)', 'TCN (final)', 'Quantile XGBoost, sampled', 'Quantile TCN, sampled']
vals = EN.loc[sel, 'v3_ratio'].values; yy = np.arange(len(sel))[::-1]
ax[1].barh(yy, vals - 1, left=1, height=0.6, color=[C[1]] * 3 + [C[0]] * 3 + [C[2]] * 2)
for yi, vv in zip(yy, vals): ax[1].text(vv + (0.01 if vv >= 1 else -0.01), yi, f'{vv:.2f}', va='center', ha='left' if vv >= 1 else 'right', fontsize=7.5, color='#0b0b0b')
ax[1].axvline(1, color='#0b0b0b', lw=1); ax[1].set_yticks(yy); ax[1].set_yticklabels(labs, fontsize=7.5)
ax[1].set_xlabel('Mean $v^3$ / observed mean $v^3$'); ax[1].set_title('(b) Wind power density ratio', loc='left', fontsize=9)
ax[1].set_xlim(0.6, 1.45); ax[1].grid(axis='x')
plt.tight_layout(); plt.savefig('figures/Figure8_energy.png', dpi=600); plt.close()
print('figures saved')

# Figures 2, 4 and 6
subprocess.run([sys.executable, 'revision/figs_v2.py', 'study', 'homog', 'importance'], check=True)
print('all eight manuscript figures written to figures/')
