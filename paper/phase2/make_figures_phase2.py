"""Figures for the Phase 2 IEEE paper. Reads only what phase2.ipynb saved (results/phase2/*.csv and fig_data.pkl);
no model is refitted here, so every number in a figure is the notebook's number.

    .venv\\Scripts\\python.exe paper\\phase2\\make_figures_phase2.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, precision_recall_curve, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'results' / 'phase2'
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
D = pickle.load(open(R / 'fig_data.pkl', 'rb'))

INK, TEAL, RED, BLUE, GREY, AMBER, PALE, PLUM = '#11222a', '#0a6970', '#b3412c', '#4f63a8', '#8a9aa0', '#c98a1b', '#e6eef0', '#7a4a8c'
NEG, POS = '#5aa9a3', '#d9693f'
PIMA_C, NH_C = '#b3412c', '#4f63a8'
TUNE_C = {'default': '#b9c4c7', 'random search': GREY, 'GA': BLUE, 'PSO': TEAL}
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.edgecolor': '#5d6b70', 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02, 'pdf.fonttype': 42, 'axes.grid': True,
    'grid.color': '#e3e9ea', 'grid.linewidth': .5, 'legend.frameon': False})
COL1, COL2 = 3.45, 7.16
SHORT = {'Pregnancies': 'Preg', 'Glucose': 'Glu (2h)', 'BloodPressure': 'DBP', 'SkinThickness': 'Skin', 'BMI': 'BMI', 'Age': 'Age',
         'Insulin2h': 'Ins 2h', 'DiabetesPedigreeFunction': 'DPF', 'InsulinFasting': 'Ins fast', 'Waist': 'Waist', 'SystolicBP': 'SBP',
         'TotalCholesterol': 'TC', 'HDL': 'HDL', 'Triglycerides': 'TG', 'FamilyHistory': 'FamHx', 'IsNHANES': 'IsNHANES', 'Outcome': 'Outcome'}
MODELS = ['RBF network', 'LVQ1', 'MLP (feedforward)', 'Elman (feedback MLP)', 'ANFIS']
MSHORT = {'RBF network': 'RBF', 'LVQ1': 'LVQ', 'MLP (feedforward)': 'MLP', 'Elman (feedback MLP)': 'Elman', 'ANFIS': 'ANFIS', 'Logistic regression': 'LR'}


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf'); fig.savefig(OUT / f'{name}.png', dpi=160); plt.close(fig); print('  wrote', name)


def tag(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left', color=INK)


merged = pd.read_csv(ROOT / 'data' / 'merged_pima_nhanes.csv')
board = pd.read_csv(R / 'leaderboard.csv'); test = pd.read_csv(R / 'test_all_models.csv')
emb = pd.read_csv(R / 'embedding_quality.csv'); clus = pd.read_csv(R / 'clustering.csv')
fsel = pd.read_csv(R / 'feature_selection.csv'); xs = pd.read_csv(R / 'cross_source.csv'); seeds = pd.read_csv(R / 'tuning_seeds.csv')
folds = pd.read_csv(R / 'model_tuning_folds.csv')
y, nh = D['y_dev'], D['nh_dev']


# ------------------------------------------------------------------ 1. study design (drawn)
def fig_design():
    fig, ax = plt.subplots(figsize=(COL2, 2.95)); ax.set_xlim(-1, 101); ax.set_ylim(-1, 42); ax.axis('off'); ax.grid(False)
    def box(x, yy, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, yy), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=.9))
        ax.text(x + w / 2, yy + h - 1.4, title, ha='center', va='top', fontsize=7.8, fontweight='bold', color=ec)
        ax.text(x + w / 2, yy + h - 5.2, body, ha='center', va='top', fontsize=6.5, color=INK, linespacing=1.4)
    def arrow(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color='#5d6b70', lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=9))
    box(0, 26, 18, 15, 'Pima (OpenML 37)', '768 women\n268 diabetic (34.9%)\nzeros recoded as missing\n8 measurements', '#f7e6e2', PIMA_C)
    box(0, 2, 18, 20, 'NHANES (CDC)', '2005-06: 688 women\n2007-08: 916 women\n83 diabetic (5.2%)\nADA outcome rule\n24 raw .xpt files', '#e5e9f5', NH_C)
    box(22.5, 6, 21.5, 31, 'Harmonise + audit', '6 shared measurements\ninsulin kept as two columns\n(2-h Pima, fasting NHANES)\n2 Pima-only, 7 NHANES-only\nlabel-defining labs excluded\nno duplicate participants\n2,372 patients x 16 inputs', '#eef3f4', TEAL)
    box(48.5, 25, 16.5, 16, 'Locked split', '80% development\n(1,897 patients)\n20% test vault\n(475, opened once)', '#f6efe0', AMBER)
    box(48.5, 2, 16.5, 19, 'Unsupervised', 'PCA / LDA / SVD\n8 nonlinear reducers\n5 clustering methods\n(labels used only\nfor scoring)', '#eef3f4', GREY)
    box(69, 18, 31, 23, 'Proposed model: nested tuning', '5 shared outer folds (source x outcome)\nin-fold scaling + KNN imputation\nRBF, LVQ, MLP, Elman, ANFIS, LR\ninner 3-fold AUC objective, budget 64\nPSO vs GA vs random search vs default\n10-seed searcher study + Wilcoxon', '#e3f0ef', TEAL)
    box(69, 0, 31, 14, 'Evaluation', 'test vault: all metrics, confusion matrices\nper-source AUC, IsNHANES ablation\nPima <-> NHANES external validation', '#f7e6e2', RED)
    arrow(18.8, 33, 22.0, 29); arrow(18.8, 12, 22.0, 15); arrow(44.5, 28, 48.0, 32); arrow(44.5, 15, 48.0, 11)
    arrow(65.5, 33, 68.5, 31); arrow(84.5, 17.5, 84.5, 14.6); arrow(65.5, 10, 68.5, 7)
    save(fig, 'fig_design')


# ------------------------------------------------------------------ 2. cohorts
def fig_cohorts():
    fig = plt.figure(figsize=(COL2, 2.45)); gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.25, 1.25, 1.7], wspace=.45)
    a = fig.add_subplot(gs[0]); g = merged.groupby(['Source', 'Cycle']).Outcome.agg(['size', 'mean']).reset_index()
    lab = ['Pima', 'NH\n05-06', 'NH\n07-08']; g = g.set_index('Cycle').loc[['Pima', '2005-2006', '2007-2008']]
    bars = a.bar(lab, g['mean'] * 100, color=[PIMA_C, NH_C, NH_C], width=.65)
    for b, n in zip(bars, g['size']):
        a.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f'n={n}', ha='center', fontsize=6.3)
    a.set_ylabel('diabetes prevalence (%)'); a.set_title('Prevalence', pad=12); tag(a, '(a)', -.45, 1.16); a.set_ylim(0, 41)
    for k, (c, ttl) in enumerate([('Glucose', '2-h OGTT glucose (mg/dL)'), ('Age', 'Age (years)')]):
        a = fig.add_subplot(gs[k + 1])
        for s, col in (('Pima', PIMA_C), ('NHANES', NH_C)):
            v = merged.loc[merged.Source == s, c].dropna(); a.hist(v, bins=30, density=True, alpha=.55, color=col, label=s)
        a.set_title(ttl, pad=12); a.set_yticks([]); tag(a, f'({"bc"[k]})', -.12, 1.16)
        if k == 0: a.legend(loc='upper right')
    a = fig.add_subplot(gs[3]); a.grid(False)
    feats = D['MEASURED']; M = merged.sort_values(['Source', 'Cycle'])[feats].isna().to_numpy().T
    a.imshow(M, aspect='auto', cmap=matplotlib.colors.ListedColormap(['#eef3f4', INK]), interpolation='nearest')
    a.set_yticks(range(len(feats))); a.set_yticklabels([SHORT[f] for f in feats], fontsize=5.8); a.set_xticks([])
    n_nh = (merged.Source == 'NHANES').sum(); a.axvline(n_nh, color=AMBER, lw=1.2)
    a.text(n_nh / 2, -1.2, 'NHANES', ha='center', fontsize=6.5, color=NH_C, fontweight='bold'); a.text(n_nh + 384, -1.2, 'Pima', ha='center', fontsize=6.5, color=PIMA_C, fontweight='bold')
    a.set_title('Missing values (dark)', pad=16); tag(a, '(d)', -.3, 1.16)
    save(fig, 'fig_cohorts')


# ------------------------------------------------------------------ 3. correlation + univariate
def fig_corr():
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 3.0), gridspec_kw={'width_ratios': [1.35, 1], 'wspace': .35})
    C = D['corr']; lab = [SHORT[c] for c in C.columns]
    im = ax[0].imshow(C, cmap='RdBu_r', vmin=-1, vmax=1); ax[0].grid(False)
    ax[0].set_xticks(range(len(lab))); ax[0].set_xticklabels(lab, rotation=60, ha='right', fontsize=5.8); ax[0].set_yticks(range(len(lab))); ax[0].set_yticklabels(lab, fontsize=5.8)
    for i in range(len(lab)):
        for j in range(len(lab)):
            if abs(C.iloc[i, j]) >= .3 and i != j: ax[0].text(j, i, f'{C.iloc[i, j]:.1f}', ha='center', va='center', fontsize=4.5, color='white' if abs(C.iloc[i, j]) > .6 else INK)
    fig.colorbar(im, ax=ax[0], fraction=.04, pad=.02); ax[0].set_title('Correlation after in-sample imputation'); tag(ax[0], '(a)', -.2)
    u = D['uni'].sort_values(); cols = [NH_C if SHORT[k] in ('Waist', 'SBP', 'TC', 'HDL', 'TG', 'FamHx', 'Ins fast') else INK for k in u.index]
    ax[1].barh([SHORT[k] for k in u.index], u.values, color=cols); ax[1].axvline(.5, color=GREY, lw=.8, ls='--'); ax[1].set_xlim(.4, .9)
    for i, v in enumerate(u.values): ax[1].text(v + .005, i, f'{v:.2f}', va='center', fontsize=6)
    ax[1].set_xlabel('univariate ROC-AUC (NHANES development patients)'); ax[1].set_title('Single-feature signal'); tag(ax[1], '(b)', -.25)
    ax[1].legend(handles=[Line2D([], [], color=NH_C, lw=5, label='NHANES-only'), Line2D([], [], color=INK, lw=5, label='shared')], loc='lower right')
    save(fig, 'fig_corr')


# ------------------------------------------------------------------ 4. embeddings grid
def fig_embeddings():
    E = D['embeddings']; ye, se = D['ye'], D['se']
    names = [n for n in E if E[n].shape[1] == 2]
    fig, axes = plt.subplots(2, len(names), figsize=(COL2, 2.45)); q = emb.set_index('method')
    for j, n in enumerate(names):
        P = E[n]
        for i, (lab, cols, ttl) in enumerate([(ye, (NEG, POS), 'diabetes'), (se, (PIMA_C, NH_C), 'source')]):
            a = axes[i, j]; a.grid(False); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(True); s.set_color('#c9d4d6'); s.set_linewidth(.4)
            o = np.argsort(lab)
            a.scatter(P[o, 0], P[o, 1], s=.6, c=np.where(lab[o] == 1, cols[1], cols[0]), linewidths=0, alpha=.75, rasterized=True)
            lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0); pad = (hi - lo) * .08
            a.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); a.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            if i == 0: a.set_title(f'{n.replace(" (RBF)", "").replace(" (ours)", "*")}\nT@10={q.loc[n, "T@10"]:.2f}', fontsize=5.8, pad=2)
        if j == 0:
            axes[0, 0].set_ylabel('colour:\ndiabetes', fontsize=6); axes[1, 0].set_ylabel('colour:\nsource', fontsize=6)
    fig.subplots_adjust(wspace=.06, hspace=.06, bottom=.12)
    mk = lambda c, l: Line2D([], [], marker='o', ls='', ms=4, color=c, label=l)
    fig.legend(handles=[mk(NEG, 'not diabetic'), mk(POS, 'diabetic'), mk(PIMA_C, 'Pima'), mk(NH_C, 'NHANES')], loc='lower center', ncol=4, fontsize=6.5, bbox_to_anchor=(.5, -.01))
    save(fig, 'fig_embeddings')


def fig_quality():
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.25), gridspec_kw={'wspace': .55})
    q = emb.sort_values('T@10'); yy = np.arange(len(q))
    for k, (c, col) in enumerate((('T@5', '#9fc4c7'), ('T@10', TEAL), ('T@30', INK))):
        ax[0].scatter(q[c], yy, color=col, s=14, label=c.replace('T@', 'k='), zorder=3)
    ax[0].hlines(yy, q[['T@5', 'T@10', 'T@30']].min(axis=1), q[['T@5', 'T@10', 'T@30']].max(axis=1), color='#c9d4d6', lw=2)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(q.method, fontsize=6.3); ax[0].set_xlabel('trustworthiness'); ax[0].legend(loc='lower right'); ax[0].set_title('Neighbourhood preservation'); tag(ax[0], '(a)', -.55)
    sc = ax[1].scatter(q['diabetes 10-NN agreement'], q['source 10-NN agreement'], s=np.clip(q.seconds, 1, 40) * 3 + 8, c=q['T@10'], cmap='viridis', edgecolor=INK, lw=.4, zorder=3)
    off = {'t-SNE': (6, -9, 'left'), 'UMAP': (2, 7, 'left'), 'SNE (ours)': (-2, -12, 'right'), 'Isomap': (-6, 4, 'right'), 'LLE': (5, 2, 'left'),
           'Kernel PCA (RBF)': (5, 2, 'left'), 'Metric MDS': (5, 0, 'left'), 'Non-metric MDS': (5, 5, 'left'), 'PCA': (5, -9, 'left'), 'LDA (supervised, 1-D)': (-5, 5, 'right')}
    for _, r in q.iterrows():
        if r.method not in off: continue
        dx, dy, ha = off[r.method]; lab = r.method.replace(' (RBF)', '').replace(' (supervised, 1-D)', '').replace('PCA', 'PCA') if r.method != 'PCA' else 'PCA, truncated SVD'
        ax[1].annotate(lab, (r['diabetes 10-NN agreement'], r['source 10-NN agreement']), fontsize=5.6, xytext=(dx, dy), textcoords='offset points', ha=ha)
    ax[1].set_xlim(.778, .878); ax[1].set_ylim(.72, 1.025)
    fig.colorbar(sc, ax=ax[1], fraction=.05, pad=.02).set_label('trustworthiness (k=10)', fontsize=6.5)
    ax[1].set_xlabel('10-NN agreement on diabetes'); ax[1].set_ylabel('10-NN agreement on source'); ax[1].set_title('What the map keeps together (size = runtime)'); tag(ax[1], '(b)', -.2)
    save(fig, 'fig_quality')


# ------------------------------------------------------------------ 5. clustering
def fig_clusters():
    E2, L = D['E2'], D['labels']
    fig = plt.figure(figsize=(COL2, 5.0)); gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.05], hspace=.85, wspace=.3)
    a = fig.add_subplot(gs[0, 0]); Xr = D['X_dev_raw']
    a.scatter(Xr.Glucose, Xr.BMI, s=1, c=np.where(y == 1, POS, NEG), rasterized=True); a.set_xlabel('glucose'); a.set_ylabel('BMI'); a.set_title('Before: raw space'); tag(a, '(a)', -.3)
    a = fig.add_subplot(gs[0, 1]); a.scatter(E2[:, 0], E2[:, 1], s=1, c=np.where(nh, NH_C, PIMA_C), rasterized=True); a.set_title('After PCA: source'); a.set_xticks([]); a.set_yticks([])
    cm = matplotlib.colors.ListedColormap([TEAL, AMBER, PLUM, BLUE, RED, GREY])
    for k, (n, lab) in enumerate(L.items()):
        a = fig.add_subplot(gs[(k + 2) // 4, (k + 2) % 4]); a.set_xticks([]); a.set_yticks([])
        noise = lab < 0
        a.scatter(E2[~noise, 0], E2[~noise, 1], s=1, c=cm(lab[~noise] % 6), rasterized=True)
        if noise.any(): a.scatter(E2[noise, 0], E2[noise, 1], s=1.5, c='#c9d4d6', marker='x', lw=.4, rasterized=True)
        r = clus.set_index('method').loc[n]
        a.set_title(f'{n.replace("Agglomerative", "Agglom.")}\nARI(diab.)={r["ARI vs diabetes"]:.2f}  sil={r.silhouette:.2f}', fontsize=6.3)
    a = fig.add_subplot(gs[2, 0:2]); w = .38; xx = np.arange(len(clus))
    a.bar(xx - w / 2, clus['NMI vs diabetes'], w, color=POS, label='NMI vs diabetes'); a.bar(xx + w / 2, clus['NMI vs source'], w, color=NH_C, label='NMI vs source')
    a.set_xticks(xx); a.set_xticklabels([m.replace('Agglomerative ', 'Agg. ').replace(' (m=1.5)', '').replace('Fuzzy c-means', 'FCM') for m in clus.method], fontsize=5.8, rotation=20); a.legend(); a.set_title('What each clustering recovers'); tag(a, '(b)', -.12)
    a = fig.add_subplot(gs[2, 2]); u = D['fcm_u'].max(1); a.hist(u, bins=30, color=TEAL); a.set_xlabel('max FCM membership'); a.set_title('Fuzzy c-means'); tag(a, '(c)', -.3)
    a = fig.add_subplot(gs[2, 3]); a.grid(False)
    hits = np.bincount(D['som_bmu'], minlength=100).reshape(10, 10); dia = np.bincount(D['som_bmu'], weights=y, minlength=100).reshape(10, 10)
    im = a.imshow(np.divide(dia, hits, out=np.full_like(dia, np.nan, dtype=float), where=hits > 0), cmap='rocket_r' if 'rocket_r' in plt.colormaps() else 'magma_r')
    a.set_xticks([]); a.set_yticks([]); a.set_title('SOM: diabetes rate'); fig.colorbar(im, ax=a, fraction=.046); tag(a, '(d)', -.35)
    save(fig, 'fig_clusters')


# ------------------------------------------------------------------ 6. feature selection
def fig_selection():
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.35), gridspec_kw={'width_ratios': [1.1, 1.1, 1.0], 'wspace': .75})
    S = D['exh_size_auc']; rng = np.random.default_rng(0); jit = rng.uniform(-.28, .28, len(S))
    ax[0].scatter(S[:, 0] + jit, S[:, 1], s=.3, c=S[:, 2], cmap='viridis', rasterized=True)
    best = S[S[:, 2].argmax()]; ax[0].scatter(best[0], best[1], marker='*', s=110, color=RED, edgecolor='white', zorder=4)
    ax[0].text(.97, .05, '$\\bigstar$ optimum\n{Preg, Glu, Waist}\nAUC %.3f' % best[1], transform=ax[0].transAxes, ha='right', fontsize=6.2, color=RED)
    ax[0].set_xlabel('subset size'); ax[0].set_ylabel('outer 5-fold AUC'); ax[0].set_ylim(S[:, 1].min() - .01, S[:, 1].max() + .01); ax[0].set_title('32,767 subsets'); tag(ax[0], '(a)', -.3)
    T = pd.DataFrame(D['sel_traces'])
    for b, ls in ((100, ':'), (400, '-')):
        for alg, col in (('GA', BLUE), ('Binary PSO', TEAL), ('Random search', GREY)):
            tr = np.vstack(T[(T.algorithm == alg) & (T.budget == b)].trace.to_list())
            ax[1].plot(np.arange(1, tr.shape[1] + 1), np.median(D['OPT_F'] - tr, 0) + 1e-5, color=col, ls=ls, lw=1, label=f'{alg}' if b == 400 else None)
    ax[1].set_yscale('log'); ax[1].set_xlabel('objective calls'); ax[1].set_ylabel('median gap to optimum'); ax[1].legend(fontsize=6, title='solid 400 / dotted 100 calls', title_fontsize=5.5); ax[1].set_title('Subset search'); tag(ax[1], '(b)', -.3)
    f = fsel.dropna(subset=['nested CV AUC (LR)']).sort_values('nested CV AUC (LR)')
    ax[2].barh(f.method.str.replace('Embedded: ', '').str.replace('Wrapper: ', '').str.replace('Filter: mutual information', 'MI filter'), f['nested CV AUC (LR)'], color=TEAL)
    for i, (v, n) in enumerate(zip(f['nested CV AUC (LR)'], f['n selected (full dev)'])): ax[2].text(v + .0003, i, f'{v:.3f} ({n})', va='center', fontsize=6)
    ax[2].set_xlim(f['nested CV AUC (LR)'].min() - .004, f['nested CV AUC (LR)'].max() + .004); ax[2].set_xlabel('nested CV AUC (features kept)'); ax[2].set_title('Selectors'); tag(ax[2], '(c)', -.6)
    save(fig, 'fig_selection')


# ------------------------------------------------------------------ 7. leaderboard dumbbell
def fig_leaderboard():
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.85), gridspec_kw={'width_ratios': [1.45, 1], 'wspace': .32})
    lr = board[board.model == 'Logistic regression'].iloc[0]
    for i, m in enumerate(MODELS):
        sub = board[board.model == m].set_index('tuning')
        ax[0].plot([sub.cv_auc.min(), sub.cv_auc.max()], [i, i], color='#d5dee0', lw=4, zorder=1)
        for t in ['default', 'random search', 'GA', 'PSO']:
            if t in sub.index:
                ax[0].errorbar(sub.loc[t, 'cv_auc'], i + {'default': -.18, 'random search': -.06, 'GA': .06, 'PSO': .18}[t], xerr=sub.loc[t, 'auc_sd'], fmt='o', ms=4,
                               color=TUNE_C[t], ecolor=TUNE_C[t], elinewidth=.7, capsize=1.5, zorder=3, label=t if i == 0 else None)
    ax[0].axvline(lr.cv_auc, color=RED, ls='--', lw=.9, label=f'logistic regression {lr.cv_auc:.3f}')
    ax[0].set_yticks(range(len(MODELS))); ax[0].set_yticklabels([MSHORT[m] for m in MODELS]); ax[0].set_xlabel('mean outer 5-fold ROC-AUC (± SD)')
    ax[0].legend(loc='upper center', bbox_to_anchor=(.5, -.2), fontsize=6, ncol=5, handletextpad=.3, columnspacing=1.0); ax[0].set_title('Default vs metaheuristic-tuned'); tag(ax[0], '(a)', -.12)
    g = board.copy(); g['label'] = g.model.map(MSHORT) + ' ' + g.tuning.map({'default': 'def', 'random search': 'RS', 'GA': 'GA', 'PSO': 'PSO'})
    ax[1].scatter(g.cv_auc, g.train_auc, c=[TUNE_C[t] for t in g.tuning], s=22, edgecolor=INK, lw=.3, zorder=3)
    lo, hi = .83, 1.0; ax[1].plot([lo, hi], [lo, hi], color=GREY, lw=.8, ls='--'); ax[1].set_xlim(lo, .93); ax[1].set_ylim(lo, hi)
    for _, r in g.iterrows():
        if r.gap_train_cv > .03 or r.cv_auc < .86: ax[1].annotate(r.label, (r.cv_auc, r.train_auc), fontsize=5.5, xytext=(3, 2), textcoords='offset points')
    ax[1].fill_between([lo, hi], [lo + .03, hi + .03], [hi + .2, hi + .2], color=RED, alpha=.06)
    ax[1].text(.835, .985, 'overfitting zone\n(train - CV > 0.03)', fontsize=6, color=RED, va='top')
    ax[1].set_xlabel('CV AUC'); ax[1].set_ylabel('training AUC'); ax[1].set_title('Fit diagnosis'); tag(ax[1], '(b)', -.25)
    save(fig, 'fig_leaderboard')


# ------------------------------------------------------------------ 8. search convergence and seed study
def fig_search():
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.3), gridspec_kw={'wspace': .38})
    TR = pd.DataFrame(D['traces'], columns=['model', 'tuning', 'fold', 'trace'])
    for k, m in enumerate(['RBF network', 'LVQ1']):
        for t, col in (('random', GREY), ('ga', BLUE), ('pso', TEAL)):
            T = np.vstack(TR[(TR.model == m) & (TR.tuning == t)].trace.to_list()); xx = np.arange(1, T.shape[1] + 1)
            ax[k].plot(xx, T.mean(0), color=col, lw=1.2, label={'random': 'random search', 'ga': 'GA', 'pso': 'PSO'}[t])
            ax[k].fill_between(xx, T.min(0), T.max(0), color=col, alpha=.12)
        ax[k].set_xlabel('evaluations'); ax[k].set_title(f'{MSHORT[m]}: best inner AUC so far'); tag(ax[k], f'({"ab"[k]})', -.22)
    ax[0].set_ylabel('inner 3-fold AUC (5 outer folds)'); ax[0].legend(loc='lower right')
    pos = 0; ticks = []
    for m in ['RBF network', 'LVQ1']:
        for s, col in (('PSO', TEAL), ('GA', BLUE), ('random search', GREY)):
            v = seeds[(seeds.model == m) & (seeds.searcher == s)].best_inner_auc.values
            bp = ax[2].boxplot(v, positions=[pos], widths=.6, patch_artist=True, showfliers=False)
            for p in bp['boxes']: p.set_facecolor(col); p.set_alpha(.55)
            for p in bp['medians']: p.set_color(INK)
            ax[2].scatter(np.full(len(v), pos) + np.random.default_rng(1).uniform(-.15, .15, len(v)), v, s=4, color=col, zorder=3)
            ticks.append((pos, f'{MSHORT[m]}\n{s.replace("random search", "RS")}')); pos += 1
        pos += .6
    ax[2].set_xticks([t[0] for t in ticks]); ax[2].set_xticklabels([t[1] for t in ticks], fontsize=5.6); ax[2].set_title('10 seeds, same objective'); tag(ax[2], '(c)', -.25)
    save(fig, 'fig_search')


# ------------------------------------------------------------------ 9. hyperparameters PSO picked
def fig_params():
    import ast
    f = folds[(folds.tuning == 'pso') & folds.model.isin(['RBF network', 'LVQ1'])].copy(); f['p'] = f.params.apply(ast.literal_eval)
    fig, ax = plt.subplots(1, 2, figsize=(COL1 * 1.2, 1.9), gridspec_kw={'wspace': .45})
    rb = f[f.model == 'RBF network']; ax[0].scatter([p['n_centers'] for p in rb.p], [p['width'] for p in rb.p], c=rb.roc_auc, cmap='viridis', s=30, edgecolor=INK, lw=.3)
    ax[0].set_xlabel('RBF centres'); ax[0].set_ylabel('width factor'); ax[0].set_title('RBF (PSO, 5 folds)')
    lv = f[f.model == 'LVQ1']; sc = ax[1].scatter(np.array([p['n_prototypes'] for p in lv.p]) + np.linspace(-.12, .12, len(lv)), [p['lr'] for p in lv.p], c=lv.roc_auc, cmap='viridis', s=30, edgecolor=INK, lw=.3)
    ax[1].set_xlabel('prototypes per class'); ax[1].set_ylabel('learning rate'); ax[1].set_yscale('log'); ax[1].set_xticks([2, 3]); ax[1].set_xlim(1.5, 3.5); ax[1].set_title('LVQ (PSO, 5 folds)')
    fig.colorbar(sc, ax=ax, fraction=.04, label='outer-fold AUC')
    save(fig, 'fig_params')


# ------------------------------------------------------------------ 10. final test
def fig_test():
    TP, yt, nht = D['TEST_P'], D['y_test'], D['nh_test']; fk = tuple(D['FINAL_KEY']); T = D['SCREEN_T']
    fig = plt.figure(figsize=(COL2, 2.5)); gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.05, 1.2, 1.2], wspace=.42)
    p = TP[fk][0]
    for k, (t, ttl) in enumerate([(.5, 'threshold 0.5'), (T, f'screening t={T:.3f}')]):
        a = fig.add_subplot(gs[k]); a.grid(False); cmx = confusion_matrix(yt, (p >= t).astype(int))
        a.imshow(cmx, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('t', ['#f4f8f8', TEAL]))
        for i in range(2):
            for j in range(2): a.text(j, i, f'{cmx[i, j]}\n{cmx[i, j] / cmx[i].sum():.0%}', ha='center', va='center', fontsize=7, color='white' if cmx[i, j] > cmx.max() / 2 else INK)
        a.set_xticks([0, 1]); a.set_xticklabels(['pred 0', 'pred 1']); a.set_yticks([0, 1]); a.set_yticklabels(['true 0', 'true 1']); a.set_title(ttl); tag(a, f'({"ab"[k]})', -.45)
    a = fig.add_subplot(gs[2])
    for key, col, ls in ((fk, RED, '-'), (('RBF network', 'pso'), TEAL, '-'), (('LVQ1', 'none'), AMBER, '-'), (('Elman (feedback MLP)', 'pso'), BLUE, '--'), (('MLP (feedforward)', 'none'), GREY, ':')):
        fpr, tpr, _ = roc_curve(yt, TP[key][0]); a.plot(fpr, tpr, color=col, ls=ls, lw=1.1, label=f'{MSHORT[key[0]]}{"" if key[1] == "none" else "-" + key[1].upper()} {roc_auc_score(yt, TP[key][0]):.3f}')
    a.plot([0, 1], [0, 1], color=GREY, lw=.6, ls=':'); a.set_xlabel('1 - specificity'); a.set_ylabel('sensitivity'); a.legend(fontsize=5.8, loc='lower right'); a.set_title('Test ROC'); tag(a, '(c)', -.3)
    a = fig.add_subplot(gs[3])
    for key, col in ((fk, RED), (('RBF network', 'pso'), TEAL), (('LVQ1', 'none'), AMBER)):
        pr, rc, _ = precision_recall_curve(yt, TP[key][0]); a.plot(rc, pr, color=col, lw=1.1, label=f'{MSHORT[key[0]]} AP={average_precision_score(yt, TP[key][0]):.2f}')
    a.axhline(yt.mean(), color=GREY, ls=':', lw=.7); a.set_xlabel('recall'); a.set_ylabel('precision'); a.legend(fontsize=6, loc='lower left'); a.set_title('Test precision-recall'); tag(a, '(d)', -.3)
    save(fig, 'fig_test')


def fig_test_bars():
    t = test.copy(); t['label'] = t.model.map(MSHORT) + ' ' + t.tuning.map({'default': 'def', 'random search': 'RS', 'GA': 'GA', 'PSO': 'PSO'})
    t = t.sort_values('roc_auc')
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.7), gridspec_kw={'wspace': .5})
    yy = np.arange(len(t))
    ax[0].hlines(yy, t.cv_auc, t.roc_auc, color='#c9d4d6', lw=2); ax[0].scatter(t.cv_auc, yy, color=GREY, s=14, label='CV (development)', zorder=3)
    ax[0].scatter(t.roc_auc, yy, color=[TUNE_C[x] for x in t.tuning], s=20, edgecolor=INK, lw=.3, zorder=4); ax[0].scatter([], [], color=TEAL, s=20, edgecolor=INK, lw=.3, label='locked test (colour = tuning, see b)')
    ax[0].set_yticks(yy); ax[0].set_yticklabels(t.label, fontsize=6); ax[0].set_xlabel('ROC-AUC'); ax[0].legend(loc='upper left', fontsize=6); ax[0].set_title('CV estimate vs test'); tag(ax[0], '(a)', -.4)
    ax[1].scatter(t.pima_auc, t.nhanes_auc, c=[TUNE_C[x] for x in t.tuning], s=26, edgecolor=INK, lw=.3, zorder=3)
    for _, r in t.iterrows():
        if r.label in ('MLP def', 'ANFIS def', 'Elman def', 'RBF def', 'LVQ def', 'ANFIS PSO', 'MLP PSO', 'Elman PSO'):
            ax[1].annotate(r.label, (r.pima_auc, r.nhanes_auc), fontsize=5.6, xytext=(4, 2) if r.label != 'Elman PSO' else (4, -7), textcoords='offset points')
    lr_ = t[t.label == 'LR def'].iloc[0]; ax[1].annotate('LR def (finalist)', (lr_.pima_auc, lr_.nhanes_auc), xytext=(.757, .858), fontsize=5.6, arrowprops=dict(arrowstyle='->', lw=.6, color=INK))
    ax[1].legend(handles=[Line2D([], [], marker='o', ls='', ms=5, color=TUNE_C[k], markeredgecolor=INK, markeredgewidth=.3, label=k) for k in TUNE_C], loc='center left', fontsize=6, title='tuning', title_fontsize=6)
    ax[1].set_xlabel('test AUC within Pima'); ax[1].set_ylabel('test AUC within NHANES'); ax[1].set_title('Per-cohort discrimination'); tag(ax[1], '(b)', -.25)
    save(fig, 'fig_test_bars')


# ------------------------------------------------------------------ 11. transfer + learning curve
def fig_transfer():
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.55), gridspec_kw={'width_ratios': [1.4, 1, 1], 'wspace': .45})
    xx = np.arange(xs.model.nunique()); w = .2; mods = list(dict.fromkeys(xs.model))
    for k, (tr, te, col) in enumerate((('Pima', 'NHANES', PIMA_C), ('NHANES', 'Pima', NH_C))):
        s = xs[(xs['train on'] == tr)].set_index('model').loc[mods]
        ax[0].bar(xx + (2 * k - 1.5) * w, s['within-source 5-fold AUC'], w, color=col, alpha=.35, label=f'{tr}: internal CV')
        ax[0].bar(xx + (2 * k - .5) * w, s['external AUC'], w, color=col, label=f'{tr} -> {te}: external')
    ax[0].set_xticks(xx); ax[0].set_xticklabels([MSHORT[m] for m in mods]); ax[0].set_ylim(.5, .95); ax[0].set_yticks([.5, .6, .7, .8, .9]); ax[0].set_ylabel('ROC-AUC (6 shared features)'); ax[0].legend(fontsize=5.6, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.13), handlelength=1, columnspacing=.8); ax[0].set_title('Cross-cohort external validation'); tag(ax[0], '(a)', -.15)
    ab = D['abl']
    for i, (m, g) in enumerate(list(ab.groupby('model', sort=False))[:1]):
        ax[1].plot([0, 1], g.cv_auc.values, 'o-', color=[RED, TEAL][i], label=m.replace(' (tuned params)', '*'))
        ax[1].plot([0, 1], g.nhanes_auc.values, 's--', color=[RED, TEAL][i], alpha=.6)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['with\nIsNHANES', 'without']); ax[1].set_ylabel('AUC (solid pooled, dashed NHANES)'); ax[1].set_title('Source-flag ablation (LR)'); tag(ax[1], '(b)', -.4)
    sz, trs, vas = D['lc']
    ax[2].plot(sz, trs.mean(1), 'o-', color=GREY, label='training'); ax[2].fill_between(sz, trs.mean(1) - trs.std(1), trs.mean(1) + trs.std(1), color=GREY, alpha=.15)
    ax[2].plot(sz, vas.mean(1), 'o-', color=TEAL, label='validation'); ax[2].fill_between(sz, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), color=TEAL, alpha=.15)
    ax[2].set_xlabel('training patients'); ax[2].set_ylabel('ROC-AUC'); ax[2].legend(fontsize=6); ax[2].set_title('Learning curve (finalist)'); tag(ax[2], '(c)', -.35)
    save(fig, 'fig_transfer')


# ------------------------------------------------------------------ 12. cost vs gain
def fig_cost():
    fig, ax = plt.subplots(figsize=(COL1, 2.3))
    for m in MODELS:
        sub = board[board.model == m]; d = sub[sub.tuning == 'default'].cv_auc.iloc[0]
        for _, r in sub[sub.tuning != 'default'].iterrows():
            ax.scatter(r.tuning_seconds, r.cv_auc - d, color=TUNE_C[r.tuning], s=24, edgecolor=INK, lw=.3, zorder=3)
            if r.tuning == 'PSO': ax.annotate(MSHORT[m], (r.tuning_seconds, r.cv_auc - d), fontsize=6, xytext=(4, -2), textcoords='offset points')
    ax.axhline(0, color=GREY, lw=.8); ax.set_xscale('log'); ax.set_xticks([15, 20, 30, 50, 100]); ax.set_xticks([], minor=True); ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.set_xlabel('search time per outer fold (s, log scale)'); ax.set_ylabel('AUC gain over default')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=TUNE_C[t], label=t) for t in ('PSO', 'GA', 'random search')], fontsize=6, loc='center right')
    ax.annotate('LVQ (GA, RS)', (75, -.0065), xytext=(-4, 6), textcoords='offset points', fontsize=6, ha='right')
    ax.set_ylim(-.012, .072); ax.set_title('What tuning buys, per model')
    save(fig, 'fig_cost')


if __name__ == '__main__':
    for f in (fig_design, fig_cohorts, fig_corr, fig_embeddings, fig_quality, fig_clusters, fig_selection, fig_leaderboard,
              fig_search, fig_params, fig_test, fig_test_bars, fig_transfer, fig_cost):
        f()
