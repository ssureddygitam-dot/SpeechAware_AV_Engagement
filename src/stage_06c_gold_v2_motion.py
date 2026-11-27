"""Stage 6C: GOLD: proposed v2 with motion, no calibration

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6C | GOLD: proposed v2 with motion, no calibration
quiet(True)
gS3 = np.concatenate([gS, motion_feats(gX)], 1)
if not done('gold_v3_fusion'):
    try:
        SAAV, DS = SAAV2, gS3.shape[1]
        run_cv('gold_v3', G_MODES, ['eng'], gV, gA, gS3, gY, GF, gChild)
    finally:
        SAAV, DS = SAAV_BASE, DS_BASE
    mark('gold_v3_fusion')
g3Extra = {'vad': lr_oof(gS3, gY, GF, ['eng'])}
N3 = {**M_NAME, 'vad': 'Speech + motion activity only', 'proposed': 'Proposed v2 (gate + motion), no calibration'}
rows, g3Stat = [], {}
for m in G_ALL:
    W_, V_ = [], []
    for s in SEEDS:
        p = get_oof('gold_v3', m, s, len(yw), ['eng'], GOLD_FOLDS, g3Extra)['p_eng']
        W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    g3Stat[m] = (pd.DataFrame(W_), pd.DataFrame(V_))
    rows.append({'Model': N3[m], **{f'Window {k}': pm(g3Stat[m][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(g3Stat[m][1][k]) for k in ['Acc', 'F1', 'AUC']}})
g3Table = pd.DataFrame(rows); g3Table.to_csv(f'{RES}/gold_v3_results.csv', index=False)
display(g3Table.style.hide(axis='index').set_caption('GOLD v3 · no calibration · unseen children · mean ± std over seeds'))
_names = dict(M_NAME); M_NAME.update(N3)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 3.8), sharey=True)
for a, k in zip(ax, ['Acc', 'F1', 'AUC']):
    hbar(a, G_ALL, [g3Stat[m][1][k].mean() for m in G_ALL], [g3Stat[m][1][k].std() for m in G_ALL], {'Acc': 'Video-level accuracy', 'F1': 'Video-level macro-F1', 'AUC': 'Video-level AUC'}[k])
show(fig, '05c_gold_v3_model_comparison')
M_NAME.clear(); M_NAME.update(_names)
