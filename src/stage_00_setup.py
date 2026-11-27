"""Stage 0: Setup

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 0 | Setup
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'soundfile', 'kagglehub', 'scikit-learn'], check=False)
import os
try:
    import cv2
    _cv_ok = hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data')
except Exception:
    _cv_ok = False
if not _cv_ok:
    _pk = ['opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless']
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q'] + _pk, check=False)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', 'opencv-python-headless'], check=False)
    print('OpenCV repaired -> runtime restarting, run this cell again')
    os.kill(os.getpid(), 9)
import re, glob, json, math, random, shutil, zipfile, time, warnings
import numpy as np, pandas as pd, cv2, soundfile as sf
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.manifold import TSNE
from scipy.stats import binomtest
from tqdm.auto import tqdm
from IPython.display import display as _ipy_display
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive'
ROOT = f'{DRIVE}/Obj3_SpeechAware_AV'
GOLD_DIR, C_GOLD, C_MP = f'{ROOT}/data/GOLD', f'{ROOT}/cache/gold', f'{ROOT}/cache/mpeng'
CKPT, RES, FIGS, STATE, TMP = f'{ROOT}/ckpt', f'{ROOT}/results', f'{ROOT}/figures', f'{ROOT}/state', '/content/tmp'
PAPER = f'{ROOT}/figures_paper'   # final paper figures only (PNG 300 dpi + PDF)
PAPER_FIGS = ['02_gold_windows', '07g_gold_published_vs_proposed', '07h_gold_final_ablation_gate', '08_multipeng_overview',
              '09c_multipeng_final_model_comparison', '10c_multipeng_final_adaptation', '12_final_summary', '13_realtime_integration_diagram',
              '14_realtime_latency_agreement', '15_closed_loop_learning_activity', '16_realtime_controller_metrics',
              '10d_multipeng_face_predictions', '17_realtime_face_voice_best', '17_realtime_face_voice_typical']
for d in [GOLD_DIR, C_GOLD, C_MP, CKPT, RES, FIGS, PAPER, STATE, TMP]:
    os.makedirs(d, exist_ok=True)

SR, WIN, HOP, T, IMG = 16000, 3.0, 1.5, 8, 112
DV, DA, DS, D = 256, 768, 4, 128
SEEDS = [42, 52, 62]
GOLD_FOLDS, MP_FOLDS, MP_K = 5, 7, 4
ENC_EPOCHS_GOLD, ENC_EPOCHS_MP, FUS_EPOCHS, FUS_PATIENCE = 12, 5, 60, 12
PRETRAINED_STEM = True
MP_HANDLE = 'ammarrashed23/multimodal-player-engagement'
RAG_DIR = f'{DRIVE}/WavLM_RAG_Final_NoSupCon_Results'
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f7fd', '#cde2fb', '#86b6ef', '#2a78d6', '#0d366b'])
CLS_COL = {0: ORANGE, 1: BLUE}
CLS_NAME = {0: 'Disengaged', 1: 'Engaged'}
M_NAME = {'vad': 'Speech activity only', 'flow': 'Flow theory (difficulty + skill)', 'audio': 'Audio only (WavLM)', 'video': 'Video only (tri-colour)',
          'late': 'Late fusion', 'concat': 'Concat fusion', 'nogate': 'Cross-attention, no gate', 'proposed': 'Proposed speech-aware gate',
          'proposed_pers': 'Proposed + personalisation'}
M_COL = {'vad': MUTED, 'flow': RED, 'audio': AQUA, 'video': ORANGE, 'late': YELLOW, 'concat': MAGENTA, 'nogate': VIOLET, 'proposed': BLUE, 'proposed_pers': GREEN}
plt.rcParams.update({'font.weight': 'bold', 'axes.labelweight': 'bold', 'figure.titleweight': 'bold', 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 10, 'axes.titlesize': 11,
                     'axes.titleweight': 'bold', 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': INK2,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'figure.dpi': 110, 'lines.linewidth': 2})


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def done(name):
    return os.path.exists(f'{STATE}/{name}.done')


def mark(name):
    open(f'{STATE}/{name}.done', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
    print(f'[saved] stage "{name}" complete')


def tsave(obj, path):
    torch.save(obj, path + '.tmp'); os.replace(path + '.tmp', path)


SHOW_EARLIER_VERSIONS = False
_QUIET = [False]


def quiet(on):
    _QUIET[0] = bool(on) and not SHOW_EARLIER_VERSIONS


def display(*a, **k):
    if not _QUIET[0]:
        _ipy_display(*a, **k)


def show(fig, name, tight=True):
    if _QUIET[0]:
        plt.close(fig); return
    if tight:
        fig.tight_layout()
    fig.savefig(f'{FIGS}/{name}.png', dpi=300, bbox_inches='tight')
    if name in PAPER_FIGS:
        for ext in ('png', 'pdf'):
            fig.savefig(f'{PAPER}/{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.show()


def walk(root, depth):
    base = root.rstrip('/').count('/')
    for dp, dn, fn in os.walk(root):
        if dp.count('/') - base >= depth:
            dn[:] = []
        yield dp, dn, fn


def hbar(ax, keys, means, stds, title, xlim=(0, 1.16), labels=None, colors=None, bold=None):
    y = np.arange(len(keys))[::-1]
    ax.barh(y, means, xerr=stds, color=colors or [M_COL[k] for k in keys], height=0.62, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for yi, k, m, s in zip(y, keys, means, stds):
        ax.text(m + (s if np.isfinite(s) else 0) + 0.015, yi, f'{m:.3f}', va='center', fontsize=9, color=INK, fontweight='bold')
    ax.set_yticks(y); ax.set_yticklabels(labels or [M_NAME[k] for k in keys]); ax.set_xlim(*xlim); ax.set_xticks(np.arange(0, 1.01, 0.2))
    if bold in keys:
        ax.get_yticklabels()[list(keys).index(bold)].set_fontweight('bold')
    ax.set_title(title, loc='left'); ax.grid(axis='y', visible=False)


def cm_plot(ax, y, yh, names, title):
    cm = confusion_matrix(y, yh, labels=list(range(len(names))))
    cn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cn, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f'{cm[i, j]}\n{cn[i, j]:.0%}', ha='center', va='center', color='#ffffff' if cn[i, j] > 0.55 else INK, fontsize=10)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names); ax.set_yticklabels(names, rotation=90, va='center')
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title, loc='left'); ax.grid(False)


print('device:', dev, '| root:', ROOT)
print('stages done:', sorted(f[:-5] for f in os.listdir(STATE) if f.endswith('.done')))
