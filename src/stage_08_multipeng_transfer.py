"""Stage 8: MultiPENG: encoder transfer from GOLD + direction-aware heads, players held out

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 8 | MultiPENG: encoder transfer from GOLD + direction-aware heads, players held out
quiet(True)
M_TASKS = ['eng', 'str']
sgk = StratifiedGroupKFold(MP_FOLDS, shuffle=True, random_state=7); MF = []
for f, (tr, te) in enumerate(sgk.split(mY, mState, mPid)):
    a, b = inner_split(tr, mPid, f); MF.append((a, b, te))
mV, mHist = [], []
for f, (tr, va, te) in enumerate(MF):
    p = f'{CKPT}/mpeng_enc_f{f}.pt'; vp = f'{C_MP}/V_f{f}.npy'
    mHist.append(train_encoder(p, mX, mY, tr, va, M_TASKS, ENC_EPOCHS_MP, init=f'{CKPT}/gold_enc_full.pt'))
    if not os.path.exists(vp):
        np.save(vp, embed(p, mX, M_TASKS))
    mV.append(np.load(vp)); print(f'fold {f}: encoder ready | best val F1 {max(h["f1"] for h in mHist[-1]):.3f}')
mark('mpeng_encoders')
M_MODES = ['video', 'audio', 'concat', 'nogate', 'proposed', 'proposed_pers']
if not done('mpeng_fusion'):
    run_cv('mpeng', M_MODES, M_TASKS, mV, mA, mS, mY, MF, mPid)
    mark('mpeng_fusion')

mExtra = {}
try:
    sub_df, par_df = pd.read_csv(f'{C_MP}/submissions.csv'), pd.read_csv(f'{C_MP}/participants.csv')
    low = lambda df: {c.lower(): c for c in df.columns}
    find = lambda df, *ks: next(c for lc, c in low(df).items() if all(k in lc for k in ks))
    sid = next(c for lc, c in low(sub_df).items() if lc in ('id', 'submission_id', 'submissionid', 'sub_id') or ('submission' in lc and 'id' in lc))
    spid, diff, game = find(sub_df, 'participant'), find(sub_df, 'diff'), find(sub_df, 'game')
    ppid = next(c for lc, c in low(par_df).items() if lc in ('id', 'participant_id') or ('participant' in lc and 'id' in lc))
    sub_df[sid], sub_df[spid], par_df[ppid] = sub_df[sid].astype(str), sub_df[spid].astype(str), par_df[ppid].astype(str)
    num = [c for c in par_df.select_dtypes('number').columns if c != ppid and 'age' not in c.lower()]
    J = MM[['sub']].merge(sub_df[[sid, spid, diff, game]].drop_duplicates(sid), left_on='sub', right_on=sid, how='left').merge(par_df[[ppid] + num], left_on=spid, right_on=ppid, how='left')
    FX = pd.concat([pd.get_dummies(J[diff].astype(str)), pd.get_dummies(J[game].astype(str)), J[num]], axis=1).astype(float)
    FX = FX.fillna(FX.mean()).fillna(0).values
    assert J[diff].notna().mean() > 0.8
    mExtra['flow'] = lr_oof(FX, mY, MF, M_TASKS); MM['difficulty'], MM['game'] = J[diff].values, J[game].values
    print('flow-theory baseline ready | difficulty levels:', sorted(MM.difficulty.dropna().astype(str).unique()))
except Exception as e:
    print('flow-theory baseline skipped:', repr(e))

M_ALL = (['flow'] if 'flow' in mExtra else []) + ['audio', 'video', 'late', 'concat', 'nogate', 'proposed', 'proposed_pers']
ye, ys = unit(mY[:, 0], mSess).round().astype(int), unit(mY[:, 1], mSess).round().astype(int); yst = state_of(ye, ys)
low_true = yst != 1; rows, mStat, mEns = [], {}, {}
for m in M_ALL:
    R, pe_, ps_ = [], [], []
    for s in SEEDS:
        o = get_oof('mpeng', m, s, len(mY), M_TASKS, MP_FOLDS, mExtra); e, st = unit(o['p_eng'], mSess), unit(o['p_str'], mSess); pe_.append(e); ps_.append(st)
        se, ss, ph = scores(ye, e), scores(ys, st), state_of(e, st)
        R.append({'Eng Acc': se['Acc'], 'Eng F1': se['F1'], 'Eng AUC': se['AUC'], 'Stress Acc': ss['Acc'], 'Stress F1': ss['F1'], 'Stress AUC': ss['AUC'],
                  'State Acc': accuracy_score(yst, ph), 'State F1': f1_score(yst, ph, average='macro'), 'Direction Acc': float((ph[low_true] == yst[low_true]).mean())})
    mStat[m] = pd.DataFrame(R); mEns[m] = (np.mean(pe_, 0), np.mean(ps_, 0))
    rows.append({'Model': M_NAME[m], **{k: pm(mStat[m][k]) for k in mStat[m].columns}})
mTable = pd.DataFrame(rows); mTable.to_csv(f'{RES}/multipeng_results.csv', index=False)
display(mTable.style.hide(axis='index').set_caption('MultiPENG · unseen players · session level · mean ± std over seeds'))
