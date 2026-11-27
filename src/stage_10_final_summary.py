"""Stage 10: Final summary

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 10 | Final summary
quiet(False)
print('GOLD · final · unseen children'); display(gFinTable.style.hide(axis='index'))
print('GOLD · published architectures'); display(bTable.style.hide(axis='index'))
print('MultiPENG · final · unseen players'); display(t5.style.hide(axis='index'))
_n, _c = dict(M_NAME), dict(M_COL)
fig, ax = plt.subplots(1, 2, figsize=(16, 4.4))
M_NAME.update(NFIN); M_COL.update({'prev': '#86b6ef', 'vm_video': VIOLET, 'vm_nogate': MUTED, 'proposed': BLUE})
hbar(ax[0], GFIN_ALL, [gFinStat[m][1]['F1'].mean() for m in GFIN_ALL], [gFinStat[m][1]['F1'].std() for m in GFIN_ALL], 'GOLD · video-level macro-F1 (unseen children)')
M_NAME.update(N5); M_COL.update(C5)
hbar(ax[1], K5, [s5[m]['State F1'].mean() for m in K5], [s5[m]['State F1'].std() for m in K5], 'MultiPENG · learner-state macro-F1 (unseen players)')
show(fig, '12_final_summary')
M_NAME.clear(); M_NAME.update(_n); M_COL.clear(); M_COL.update(_c)

json.dump(dict(rag_checkpoint=RAG_PATH if RAG_OK else None, rag_tensors_loaded=int(RAG_LOADED), gold_final_tag=GF_TAG, eng_thr=int(ENG_THR), stress_thr=int(STR_THR), seeds=SEEDS,
               gold_final_video_f1=float(gFinStat['proposed'][1]['F1'].mean()),
               gold_best_published_video_f1=float(max(bStat[b_][1]['F1'].mean() for b_ in BASES)), multipeng_final_state_f1=float(s5['final']['State F1'].mean()),
               nested_fallback_gated_runs=f'{picks.count("proposed")}/{len(picks)}'), open(f'{RES}/summary.json', 'w'), indent=2)
print('everything saved in', ROOT)
