"""Stage 6B: GOLD improved: child-wise calibration + facial-motion activity

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6B | GOLD improved: child-wise calibration + facial-motion activity
quiet(True)
def motion_feats(Xw, bs=256):
    out = []
    for i in range(0, len(Xw), bs):
        d = np.abs(np.diff(Xw[i:i + bs].astype(np.float32).mean(-1) / 255.0, axis=1))
        out.append(np.stack([d.mean((1, 2, 3)), d[:, :, 22:58, 8:104].mean((1, 2, 3)), d[:, :, 66:106, 20:92].mean((1, 2, 3)), d.mean((2, 3)).std(1)], 1))
    return np.concatenate(out).astype(np.float32)


if 'SAAV_BASE' not in globals():
    SAAV_BASE, DS_BASE = SAAV, DS
if 'DA_BASE' not in globals():
    DA_BASE = DA


class SAAV2(SAAV_BASE):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__(mode, tasks, p)
        s.act = nn.Sequential(nn.Linear(DS, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))

    def forward(s, v, a, sp):
        if s.mode != 'proposed':
            return super().forward(v, a, sp)
        if s.training:
            a = a * (torch.rand(len(a), 1, 1, device=a.device) > 0.15).float()
        hv, ha = s.tv(s.pv(v) + s.pos), s.ta(s.pa(a) + s.pos); zv, za = hv.mean(1), ha.mean(1)
        zc = s.xatt(hv, ha, ha, need_weights=False)[0].mean(1) + za
        g = torch.sigmoid(s.gate(torch.cat([zv, za, sp], 1)) + s.sp_bias(sp))
        z = s.norm(zv + g * zc + s.act(sp)); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


gS2 = pers_norm(np.concatenate([gS, motion_feats(gX)], 1), gChild)
gA2, gV2 = pers_norm(gA, gChild), [pers_norm(v, gChild) for v in gV]
if not done('gold_v2_fusion'):
    try:
        SAAV, DS = SAAV2, gS2.shape[1]
        run_cv('gold_v2', G_MODES, ['eng'], gV2, gA2, gS2, gY, GF, gChild)
    finally:
        SAAV, DS = SAAV_BASE, DS_BASE
    mark('gold_v2_fusion')
g2Extra = {'vad': lr_oof(gS2, gY, GF, ['eng'])}
N2 = {**M_NAME, 'vad': 'Speech + motion activity only', 'proposed': 'Proposed v2 (gate + activity + calibration)'}
rows, g2Stat, g2Ens = [], {}, {}
for m in G_ALL:
    W_, V_, ps = [], [], []
    for s in SEEDS:
        p = get_oof('gold_v2', m, s, len(yw), ['eng'], GOLD_FOLDS, g2Extra)['p_eng']; ps.append(p)
        W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    g2Ens[m] = np.mean(ps, 0); g2Stat[m] = (pd.DataFrame(W_), pd.DataFrame(V_))
    rows.append({'Model': N2[m], **{f'Window {k}': pm(g2Stat[m][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(g2Stat[m][1][k]) for k in ['Acc', 'F1', 'AUC']}})
pe2 = (unit(g2Ens['proposed'], gVid) >= 0.5).astype(int)
for r, m in zip(rows, G_ALL):
    o = (unit(g2Ens[m], gVid) >= 0.5).astype(int); b, c = int(((pe2 == yv) & (o != yv)).sum()), int(((pe2 != yv) & (o == yv)).sum())
    r['McNemar p vs proposed'] = '—' if m == 'proposed' else f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'
rows.append({'Model': 'Proposed v1 (no calibration, for reference)', **{f'Window {k}': pm(gStat['proposed'][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(gStat['proposed'][1][k]) for k in ['Acc', 'F1', 'AUC']}, 'McNemar p vs proposed': ''})
g2Table = pd.DataFrame(rows); g2Table.to_csv(f'{RES}/gold_v2_results.csv', index=False)
display(g2Table.style.hide(axis='index').set_caption('GOLD v2 · child-wise calibrated · unseen children · mean ± std over seeds'))

_names = dict(M_NAME); M_NAME.update(N2)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 3.8), sharey=True)
for a, k in zip(ax, ['Acc', 'F1', 'AUC']):
    hbar(a, G_ALL, [g2Stat[m][1][k].mean() for m in G_ALL], [g2Stat[m][1][k].std() for m in G_ALL], {'Acc': 'Video-level accuracy', 'F1': 'Video-level macro-F1', 'AUC': 'Video-level AUC'}[k])
show(fig, '05b_gold_v2_model_comparison')
fig, ax = plt.subplots(1, 4, figsize=(16, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
for a, m in zip(ax[:3], ['video', 'audio', 'proposed']):
    cm_plot(a, yv, (unit(g2Ens[m], gVid) >= 0.5).astype(int), ['Disengaged', 'Engaged'], M_NAME[m])
for m in G_ALL:
    fpr, tpr, _ = roc_curve(yv, unit(g2Ens[m], gVid)); ax[3].plot(fpr, tpr, color=M_COL[m], lw=2.6 if m == 'proposed' else 1.6, label=f'{M_NAME[m]} ({roc_auc_score(yv, unit(g2Ens[m], gVid)):.2f})')
ax[3].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[3].set_xlabel('False positive rate'); ax[3].set_ylabel('True positive rate')
ax[3].set_title('ROC · video level (seed ensemble)', loc='left'); ax[3].legend(fontsize=7, loc='lower right')
show(fig, '06b_gold_v2_confusion_roc')
M_NAME.clear(); M_NAME.update(_names)
