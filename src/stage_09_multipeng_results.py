"""Stage 9: MultiPENG results and adaptation policy

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 9 | MultiPENG results and adaptation policy
quiet(True)
fig, ax = plt.subplots(1, 4, figsize=(19, 4.1), sharey=True)
for a, (k, ttl) in zip(ax, [('Eng F1', 'Engagement macro-F1'), ('Stress F1', 'Stress macro-F1'), ('State F1', 'Boredom / flow / anxiety macro-F1'), ('Direction Acc', 'Correct adaptation direction')]):
    hbar(a, M_ALL, [mStat[m][k].mean() for m in M_ALL], [mStat[m][k].std() for m in M_ALL], ttl)
show(fig, '09_multipeng_model_comparison')

best_m = max(['proposed', 'proposed_pers'], key=lambda m: mStat[m]['State F1'].mean()); pe_, ps_ = mEns[best_m]; ph = state_of(pe_, ps_)
fig, ax = plt.subplots(1, 4, figsize=(19, 4.3), gridspec_kw=dict(width_ratios=[1.05, 1.2, 1.1, 1.2]))
cm_plot(ax[0], yst, ph, STATE_NAME, f'Learner state · {M_NAME[best_m]}')
for st in range(3):
    ax[1].scatter(pe_[yst == st], ps_[yst == st], s=16, color=ST_COL[st], edgecolor=SURF, linewidth=0.5, alpha=0.85, label=STATE_NAME[st])
ax[1].axvline(0.5, color=INK2, lw=1, ls='--'); ax[1].plot([0, 0.5], [0.5, 0.5], color=INK2, lw=1, ls='--')
for (x, y_), tx in zip([(0.25, 0.04), (0.75, 0.04), (0.25, 0.93)], ACTION):
    ax[1].text(x, y_, tx, ha='center', fontsize=9, color=INK2)
ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1); ax[1].set_xlabel('Predicted P(engaged)'); ax[1].set_ylabel('Predicted P(stressed)'); ax[1].set_title('Decision map (true state in colour)', loc='left'); ax[1].legend(fontsize=8, loc='center right')
lowp = yst[low_true]; rec = float((pe_[low_true] < 0.5).mean())
names = ['Always easier', 'Always harder', 'Engagement only\n(random direction)', 'Direction-aware\n(proposed)']
vals = [float((lowp == 2).mean()), float((lowp == 0).mean()), 0.5 * rec, float((ph[low_true] == lowp).mean())]
ax[2].bar(names, vals, color=[MUTED, MUTED, MUTED, BLUE], width=0.62)
for i, v in enumerate(vals):
    ax[2].text(i, v + 0.02, f'{v:.2f}', ha='center')
ax[2].set_ylim(0, 1.05); ax[2].set_title('Right adaptation for disengaged sessions', loc='left'); ax[2].tick_params(axis='x', labelsize=8); ax[2].grid(axis='x', visible=False)
if 'difficulty' in MM:
    dS = MM.drop_duplicates('sess').difficulty.astype(str).values; lv = sorted(pd.unique(dS)); tab = pd.crosstab(pd.Series(dS), pd.Series(ph), normalize='index').reindex(index=lv, columns=range(3), fill_value=0)
    bot = np.zeros(len(lv))
    for st in range(3):
        ax[3].bar(lv, tab[st].values, bottom=bot, color=ST_COL[st], label=ACTION[st], width=0.62, edgecolor=SURF, linewidth=1.5); bot += tab[st].values
    ax[3].set_xlabel('Difficulty played'); ax[3].set_title('Recommended action by difficulty', loc='left'); ax[3].legend(fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.2)); ax[3].grid(axis='x', visible=False)
else:
    pa = pd.DataFrame(dict(p=SESS.pid.values, ok=ph == yst)).groupby('p').ok.mean().sort_values()
    ax[3].bar(range(len(pa)), pa.values, color=BLUE, width=0.72); ax[3].set_xticks([]); ax[3].set_xlabel('Players (sorted)'); ax[3].set_title('State accuracy per unseen player', loc='left'); ax[3].grid(axis='x', visible=False)
show(fig, '10_multipeng_adaptation')

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); fc = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]
for f, h in enumerate(mHist):
    ax[0].plot([x['loss'] for x in h], color=fc[f % 7], marker='o', ms=4, label=f'Fold {f + 1}'); ax[1].plot([x['f1'] for x in h], color=fc[f % 7], marker='o', ms=4, label=f'Fold {f + 1}')
ax[0].set_title('GOLD → MultiPENG transfer · training loss', loc='left'); ax[1].set_title('Validation macro-F1 (unseen players)', loc='left'); ax[1].legend(ncol=4, fontsize=8)
for a in ax:
    a.set_xlabel('Epoch')
show(fig, '11_multipeng_encoder_curves')
