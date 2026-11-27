"""Stage 6G: GOLD final: speech-aware model with tri-colour face evidence + VideoMAE video stream + gated voice

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6G | GOLD final: speech-aware model with tri-colour face evidence + VideoMAE video stream + gated voice
quiet(False)
VM_DIM = FEAT['vmae'].shape[1]


class SAAV6(SAAV3):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__(mode, tasks, p)
        s.vm = nn.Sequential(nn.LayerNorm(VM_DIM), nn.Dropout(p), nn.Linear(VM_DIM, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.vmix = nn.Sequential(nn.Linear(2 * D, D), nn.Sigmoid())

    def forward(s, v, a, sp):
        if s.training and s.mode not in ('video', 'audio'):
            a = a * (torch.rand(len(a), 1, 1, device=a.device) > 0.15).float()
        fe, vm = s.ev(v[:, :T]), s.vm(v[:, T:]); r = s.vmix(torch.cat([fe, vm], 1))
        zv, za = r * fe + (1 - r) * vm, s.ta(s.pa(a) + s.pos).mean(1); g = torch.ones(len(v), 1, device=v.device)
        if s.mode == 'video':
            z = zv
        elif s.mode == 'nogate':
            z = zv + za + s.act(sp)
        else:
            g = torch.sigmoid(s.gate(torch.cat([zv, za, sp], 1)) + s.sp_bias(sp)); z = zv + g * za + s.act(sp)
        z = s.norm(z); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


gV6 = [np.concatenate([gE[f], FEAT['vmae']], 1).astype(np.float32) for f in range(GOLD_FOLDS)]
V6_TAG, V6_MARK = ('gold_v6_vmae_rag', 'gold_v6_rag_fusion') if RAG_OK else ('gold_v6_vmae', 'gold_v6_fusion')
if not done(V6_MARK):
    try:
        SAAV, DS, DA = SAAV6, gFinS.shape[1], gFinDA
        run_cv(V6_TAG, ['video', 'nogate', 'proposed'], ['eng'], gV6, gFinA, gFinS, gY, GF, gChild)
    finally:
        SAAV, DS, DA = SAAV_BASE, DS_BASE, DA_BASE
    mark(V6_MARK)

VOICE = 'WavLM-RAG voice' if RAG_OK else 'WavLM voice'
P6 = lambda m: 'prev' if m == 'proposed' else m
if not globals().get('VM_FINAL'):
    _G5 = (gFinStat, gFinEns, NFIN, list(GFIN_ALL))   # snapshot of the pre-VideoMAE model, so re-running this cell is safe
elif '_G5' not in globals():
    raise RuntimeError('Stage 6G already ran in this session with older code: restart the runtime and run all cells (everything is cached).')
g5S_, g5E_, g5N_, g5ALL_ = _G5
g6Stat, g6Ens = {P6(m): g5S_[m] for m in g5ALL_}, {P6(m): g5E_[m] for m in g5ALL_}
for m, k in [('video', 'vm_video'), ('nogate', 'vm_nogate'), ('proposed', 'proposed')]:
    W_, V_, ps = [], [], []
    for s in SEEDS:
        p = get_oof(V6_TAG, m, s, len(yw), ['eng'], GOLD_FOLDS, {})['p_eng']; ps.append(p); W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    g6Ens[k], g6Stat[k] = np.mean(ps, 0), (pd.DataFrame(W_), pd.DataFrame(V_))
G6_ALL = [P6(m) for m in g5ALL_] + ['vm_video', 'vm_nogate', 'proposed']
N6 = {**{P6(m): g5N_[m] for m in g5ALL_}, 'prev': f'Proposed without VideoMAE stream (tri-colour face + {VOICE})', 'vm_video': 'Tri-colour face + VideoMAE, no voice',
      'vm_nogate': f'Tri-colour face + VideoMAE + motion + {VOICE}, no gate', 'proposed': f'Proposed: tri-colour face + VideoMAE + speech-gated {VOICE} + motion'}
pe6 = (unit(g6Ens['proposed'], gVid) >= 0.5).astype(int)


def mcn(e):
    o = (unit(e, gVid) >= 0.5).astype(int); b, c = int(((pe6 == yv) & (o != yv)).sum()), int(((pe6 != yv) & (o == yv)).sum())
    return f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'


def delong(y, p1, p2):
    from scipy.stats import norm
    y = np.asarray(y).astype(int); pos, neg = y == 1, y == 0

    def comp(p):
        X, Y_ = p[pos], p[neg]; psi = (X[:, None] > Y_[None]).astype(float) + 0.5 * (X[:, None] == Y_[None])
        return psi.mean(), psi.mean(1), psi.mean(0)
    a1, v1, w1 = comp(np.asarray(p1)); a2, v2, w2 = comp(np.asarray(p2))
    S = np.cov(np.vstack([v1, v2])) / pos.sum() + np.cov(np.vstack([w1, w2])) / neg.sum()
    d, se = a1 - a2, np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-12))
    return d, d - 1.96 * se, d + 1.96 * se, float(2 * norm.sf(abs(d) / se))


pv6 = unit(g6Ens['proposed'], gVid)


def row6(name, st, e, extra=None):
    r = {'Model': name, **(extra or {}), **{f'Window {k}': pm(st[0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(st[1][k]) for k in ['Acc', 'F1', 'AUC']},
         'McNemar p vs proposed': '—' if e is None else mcn(e)}
    if e is None:
        r['Video AUC gain of proposed [95% CI]'], r['DeLong p vs proposed'] = '—', '—'
    else:
        d, lo, hi, p = delong(yv, pv6, unit(e, gVid))
        r['Video AUC gain of proposed [95% CI]'], r['DeLong p vs proposed'] = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]', f'{p:.3f}'
    return r


g6Table = pd.DataFrame([row6(N6[m], g6Stat[m], None if m == 'proposed' else g6Ens[m]) for m in G6_ALL]); g6Table.to_csv(f'{RES}/gold_final_results.csv', index=False)
display(g6Table.style.hide(axis='index').set_caption('GOLD final · ablation · unseen children · mean ± std over seeds'))
bTable = pd.DataFrame([row6(v[0], bStat[k], bEns[k], {'Modality': v[1]}) for k, v in BASES.items()] + [row6(N6['proposed'], g6Stat['proposed'], None, {'Modality': 'Audio-visual'})])
bTable.to_csv(f'{RES}/gold_published_baselines.csv', index=False)
display(bTable.style.hide(axis='index').set_caption('GOLD · published architectures vs proposed · unseen children · mean ± std over seeds'))

_n, _c = dict(M_NAME), dict(M_COL); M_NAME.update({**N6, **NB, 'proposed': N6['proposed']}); M_COL.update({**CB, 'prev': '#86b6ef', 'vm_video': VIOLET, 'vm_nogate': MUTED})
KB6 = list(BASES) + ['proposed']; SB6 = {**bStat, 'proposed': g6Stat['proposed']}; EB6 = {**bEns, 'proposed': g6Ens['proposed']}
SHORT_B = {'r50lstm': 'ResNet-50 + BiLSTM', 'vittf': 'ViT-B/16 + transformer', 'videomae': 'VideoMAE-B', 'w2v': 'wav2vec 2.0-B + BiLSTM',
           'hubert': 'HuBERT-B + BiLSTM', 'avcat': 'VideoMAE + HuBERT (early fusion)', 'proposed': 'Proposed'}
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1, 0.72, 1.0], wspace=0.12))
nm6 = lambda m: SHORT_B[m] if m in SHORT_B else M_NAME[m]
labs = [nm6(m) for m in KB6]
hbar(ax[0], KB6, [SB6[m][1]['F1'].mean() for m in KB6], [SB6[m][1]['F1'].std() for m in KB6], 'Video-level macro-F1', labels=labs, bold='proposed')
hbar(ax[1], KB6, [SB6[m][1]['AUC'].mean() for m in KB6], [SB6[m][1]['AUC'].std() for m in KB6], 'Video-level AUC', labels=labs, bold='proposed'); ax[1].set_yticklabels([])
for m in sorted(KB6, key=lambda q: q == 'proposed'):
    sc = unit(EB6[m], gVid); fpr, tpr, _ = roc_curve(yv, sc)
    ax[2].plot(fpr, tpr, color=M_COL[m], lw=2.8 if m == 'proposed' else 1.4, alpha=1 if m == 'proposed' else 0.85, drawstyle='steps-post',
               label=f'{nm6(m)}  {roc_auc_score(yv, sc):.3f}')
ax[2].plot([0, 1], [0, 1], color=MUTED, lw=1, ls='--'); ax[2].set_xlim(-0.02, 1.02); ax[2].set_ylim(-0.02, 1.02); ax[2].set_aspect('equal')
ax[2].set_xlabel('False positive rate'); ax[2].set_ylabel('True positive rate'); ax[2].set_title('ROC · video level (seed ensemble)', loc='left')
h_, l_ = ax[2].get_legend_handles_labels(); o_ = [l_.index(f) for f in sorted(l_, key=lambda s: -float(s.split()[-1]))]
ax[2].legend([h_[i] for i in o_], [l_[i] for i in o_], fontsize=8, loc='upper left', bbox_to_anchor=(1.03, 1.0), title='Model  AUC', title_fontsize=8.5, alignment='left')
for a_, t_ in zip(ax, 'abc'):
    _tag(a_, t_, x=-0.03 if t_ != 'a' else -0.02)
show(fig, '07g_gold_published_vs_proposed')

SHORT_A = {'prev': 'Proposed without VideoMAE', 'vm_video': 'Face + VideoMAE, no voice', 'vm_nogate': 'Face + VideoMAE + voice, no gate', 'proposed': 'Proposed (full model)'}
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.3))
hbar(ax[0], G6_ALL, [g6Stat[m][1]['F1'].mean() for m in G6_ALL], [g6Stat[m][1]['F1'].std() for m in G6_ALL], 'Ablation · video-level macro-F1',
     labels=[SHORT_A.get(m, N6[m]) for m in G6_ALL], colors=[BLUE if m == 'proposed' else '#c9c8c0' for m in G6_ALL], bold='proposed')
po6 = get_oof(V6_TAG, 'proposed', SEEDS[0], len(yw), ['eng'], GOLD_FOLDS, {}); gate6 = np.asarray(po6['gate']); spr = gS3[:, 0]
edges = np.array([0, 0.02, 0.2, 0.4, 0.6, 0.8, 1.0001]); mids = (edges[:-1] + edges[1:]) / 2; mids[0] = 0
for c in [0, 1]:
    k = yw == c
    ax[1].scatter(spr[k], gate6[k], s=9, color=CLS_COL[c], alpha=0.28, linewidth=0)
    med = [np.median(gate6[k & (spr >= lo) & (spr < hi)]) if (k & (spr >= lo) & (spr < hi)).sum() >= 5 else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
    ax[1].plot(mids, med, color=CLS_COL[c], lw=2.4, marker='o', ms=6, mec=SURF, mew=1.2, label=f'{CLS_NAME[c]} (median per speech bin)')
ax[1].set_xlim(-0.03, 1.03); ax[1].set_ylim(0, 1)
ax[1].set_xlabel('Share of window with speech'); ax[1].set_ylabel('Gate value (weight on voice)')
ax[1].set_title(f'Speech-aware gate · final model (seed {SEEDS[0]}, all test windows)', loc='left'); ax[1].legend(loc='upper left', fontsize=9)
_tag(ax[0], 'a'); _tag(ax[1], 'b', x=-0.06)
show(fig, '07h_gold_final_ablation_gate')
M_NAME.clear(); M_NAME.update(_n); M_COL.clear(); M_COL.update(_c)
VM_FINAL = True
GF_TAG, gFinTable, gFinStat, gFinEns, NFIN, GFIN_ALL = V6_TAG, g6Table, g6Stat, g6Ens, N6, G6_ALL
print('final GOLD model:', NFIN['proposed'])
