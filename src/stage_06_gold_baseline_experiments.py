"""Stage 6: GOLD experiments: children held out, 5 folds x 3 seeds

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6 | GOLD experiments: children held out, 5 folds x 3 seeds
quiet(True)
G_MODES = ['video', 'audio', 'concat', 'nogate', 'proposed']
if not done('gold_fusion'):
    run_cv('gold', G_MODES, ['eng'], gV, gA, gS, gY, GF, gChild)
    mark('gold_fusion')
gExtra = {'vad': lr_oof(gS, gY, GF, ['eng'])}
G_ALL = ['vad', 'audio', 'video', 'late', 'concat', 'nogate', 'proposed']
yw = gY[:, 0]; yv = unit(yw, gVid).round().astype(int); rows, gStat, gEns = [], {}, {}
for m in G_ALL:
    W_, V_, ps = [], [], []
    for s in SEEDS:
        p = get_oof('gold', m, s, len(yw), ['eng'], GOLD_FOLDS, gExtra)['p_eng']; ps.append(p)
        W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    gEns[m] = np.mean(ps, 0); gStat[m] = (pd.DataFrame(W_), pd.DataFrame(V_))
    rows.append({'Model': M_NAME[m], **{f'Window {k}': pm(gStat[m][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(gStat[m][1][k]) for k in ['Acc', 'F1', 'AUC']}})
pe = (unit(gEns['proposed'], gVid) >= 0.5).astype(int)
for r, m in zip(rows, G_ALL):
    o = (unit(gEns[m], gVid) >= 0.5).astype(int); b, c = int(((pe == yv) & (o != yv)).sum()), int(((pe != yv) & (o == yv)).sum())
    r['McNemar p vs proposed'] = '—' if m == 'proposed' else f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'
gTable = pd.DataFrame(rows); gTable.to_csv(f'{RES}/gold_results.csv', index=False)
display(gTable.style.hide(axis='index').set_caption('GOLD · unseen children · mean ± std over seeds'))

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for a, k in zip(ax, ['Acc', 'F1', 'AUC']):
    hbar(a, G_ALL, [gStat[m][1][k].mean() for m in G_ALL], [gStat[m][1][k].std() for m in G_ALL], {'Acc': 'Video-level accuracy', 'F1': 'Video-level macro-F1', 'AUC': 'Video-level AUC'}[k])
show(fig, '05_gold_model_comparison')

fig, ax = plt.subplots(1, 4, figsize=(16, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
for a, m in zip(ax[:3], ['video', 'audio', 'proposed']):
    cm_plot(a, yv, (unit(gEns[m], gVid) >= 0.5).astype(int), ['Disengaged', 'Engaged'], M_NAME[m])
for m in G_ALL:
    fpr, tpr, _ = roc_curve(yv, unit(gEns[m], gVid)); ax[3].plot(fpr, tpr, color=M_COL[m], lw=2.6 if m == 'proposed' else 1.6, label=f'{M_NAME[m]} ({roc_auc_score(yv, unit(gEns[m], gVid)):.2f})')
ax[3].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[3].set_xlabel('False positive rate'); ax[3].set_ylabel('True positive rate')
ax[3].set_title('ROC · video level (seed ensemble)', loc='left'); ax[3].legend(fontsize=7.5, loc='lower right')
show(fig, '06_gold_confusion_roc')

po = get_oof('gold', 'proposed', SEEDS[0], len(yw), ['eng'], GOLD_FOLDS, gExtra)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for c in [0, 1]:
    ax[0].scatter(gS[yw == c, 0], po['gate'][yw == c], s=22, color=CLS_COL[c], edgecolor=SURF, linewidth=0.6, alpha=0.85, label=CLS_NAME[c])
bins = np.linspace(0, 1, 7); bi = np.clip(np.digitize(gS[:, 0], bins) - 1, 0, 5)
ax[0].plot((bins[:-1] + bins[1:]) / 2, [po['gate'][bi == b].mean() if (bi == b).any() else np.nan for b in range(6)], color=INK, marker='o', ms=6, label='Binned mean')
ax[0].set_xlabel('Speech ratio in window'); ax[0].set_ylabel('Mean gate value (weight on voice)'); ax[0].set_title('The gate opens when the child speaks', loc='left'); ax[0].legend()
emb = TSNE(2, perplexity=min(30, len(yw) // 4), random_state=0, init='pca').fit_transform(po['z'])
for c in [0, 1]:
    ax[1].scatter(emb[yw == c, 0], emb[yw == c, 1], s=22, color=CLS_COL[c], edgecolor=SURF, linewidth=0.6, label=CLS_NAME[c])
ax[1].set_title('t-SNE of fused embeddings (test folds)', loc='left'); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].grid(False); ax[1].legend()
pc = pd.DataFrame(dict(c=gChild, ok=((gEns['proposed'] >= 0.5).astype(int) == yw))).groupby('c').ok.mean().sort_values()
ax[2].bar(range(len(pc)), pc.values, color=BLUE, width=0.72); ax[2].axhline(pc.mean(), color=INK2, lw=1, ls='--')
ax[2].text(len(pc) - 0.5, pc.mean() + 0.02, f'mean {pc.mean():.2f}', ha='right', color=INK2, fontsize=9)
ax[2].set_xticks([]); ax[2].set_xlabel('Children (sorted)'); ax[2].set_ylim(0, 1.08); ax[2].set_title('Window accuracy per unseen child · proposed', loc='left'); ax[2].grid(axis='x', visible=False)
show(fig, '07_gold_gate_embedding_children')
