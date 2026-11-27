"""Stage 9B: MultiPENG: context-aware (difficulty + skill) + frozen GOLD face encoder + motion + gated voice

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 9B | MultiPENG: context-aware (difficulty + skill) + frozen GOLD face encoder + motion + gated voice
quiet(True)
class SAAV4(nn.Module):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__(); s.mode, s.tasks = mode, tasks
        s.pv = nn.Sequential(nn.LayerNorm(DV), nn.Dropout(p), nn.Linear(DV, D))
        s.pa = nn.Sequential(nn.LayerNorm(DA), nn.Dropout(p), nn.Linear(DA, D))
        s.pos = nn.Parameter(torch.zeros(1, T, D)); nn.init.trunc_normal_(s.pos, std=0.02)
        mk = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, p, batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        s.tv, s.ta = mk(), mk()
        s.ctx = nn.Sequential(nn.Linear(CK, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.act = nn.Sequential(nn.Linear(NA, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.gate = nn.Sequential(nn.Linear(3 * D + NA, D), nn.GELU(), nn.Linear(D, D)); s.sp_bias = nn.Linear(NA, 1)
        s.cat = nn.Sequential(nn.Linear(2 * D, D), nn.GELU())
        s.norm, s.drop = nn.LayerNorm(D), nn.Dropout(p)
        s.head, s.hv, s.ha = [nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks}) for _ in range(3)]

    def forward(s, v, a, sp):
        act, c = sp[:, :NA], sp[:, NA:]
        if s.training and s.mode in ('concat', 'nogate', 'proposed'):
            a = a * (torch.rand(len(a), 1, 1, device=a.device) > 0.15).float()
        zc = s.ctx(c); zv = s.tv(s.pv(v) + s.pos).mean(1); za = s.ta(s.pa(a) + s.pos).mean(1)
        g = torch.ones(len(v), 1, device=v.device)
        if s.mode == 'ctx':
            z = zc
        elif s.mode == 'video':
            z = zc + zv
        elif s.mode == 'audio':
            z = zc + za
        elif s.mode == 'concat':
            z = zc + s.cat(torch.cat([zv, za], 1))
        elif s.mode == 'nogate':
            z = zc + zv + za + s.act(act)
        else:
            g = torch.sigmoid(s.gate(torch.cat([zv, za, zc, act], 1)) + s.sp_bias(act))
            z = zc + zv + g * za + s.act(act)
        z = s.norm(z); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


vp = f'{C_MP}/V_goldenc.npy'
if not os.path.exists(vp):
    np.save(vp, embed(f'{CKPT}/gold_enc_full.pt', mX, ['eng']))
mVg = np.load(vp)
mp_mot = f'{C_MP}/motion.npy'
if not os.path.exists(mp_mot):
    np.save(mp_mot, motion_feats(mX))
mAct = np.concatenate([mS, np.load(mp_mot)], 1).astype(np.float32)
NA, CK = mAct.shape[1], FX.shape[1]
mS4 = np.concatenate([mAct, FX], 1).astype(np.float32)
X_MODES = ['ctx', 'video', 'audio', 'concat', 'nogate', 'proposed', 'proposed_pers']
if not done('mpeng_v2_fusion'):
    try:
        SAAV = SAAV4
        run_cv('mpeng_v2', X_MODES, M_TASKS, [mVg] * MP_FOLDS, mA, mS4, mY, MF, mPid)
    finally:
        SAAV = SAAV_BASE
    mark('mpeng_v2_fusion')

x2Extra = {'flow': mExtra['flow'], 'ctxact': lr_oof(np.concatenate([FX, mAct], 1), mY, MF, M_TASKS)}
NX = {'flow': 'Flow theory (difficulty + skill)', 'ctxact': 'Context + activity (logistic)', 'ctx': 'Context only (neural)', 'video': 'Context + face',
      'audio': 'Context + voice', 'concat': 'Context + face + voice, concat', 'nogate': 'Context + face + voice + activity, no gate',
      'proposed': 'Context-aware speech gate', 'proposed_pers': 'Context-aware speech gate + personalisation'}
CX = {'flow': RED, 'ctxact': MUTED, 'ctx': '#86b6ef', 'video': ORANGE, 'audio': AQUA, 'concat': MAGENTA, 'nogate': VIOLET, 'proposed': BLUE, 'proposed_pers': GREEN}
X_ALL = list(NX)
rows, xStat, xEns = [], {}, {}
for m in X_ALL:
    R, pe_, ps_ = [], [], []
    for s in SEEDS:
        o = get_oof('mpeng_v2', m, s, len(mY), M_TASKS, MP_FOLDS, x2Extra)
        e, st = unit(o['p_eng'], mSess), unit(o['p_str'], mSess); pe_.append(e); ps_.append(st)
        se, ss, ph = scores(ye, e), scores(ys, st), state_of(e, st)
        R.append({'Eng Acc': se['Acc'], 'Eng F1': se['F1'], 'Eng AUC': se['AUC'], 'Stress Acc': ss['Acc'], 'Stress F1': ss['F1'], 'Stress AUC': ss['AUC'],
                  'State Acc': accuracy_score(yst, ph), 'State F1': f1_score(yst, ph, average='macro'), 'Direction Acc': float((ph[low_true] == yst[low_true]).mean())})
    xStat[m] = pd.DataFrame(R); xEns[m] = (np.mean(pe_, 0), np.mean(ps_, 0))
    rows.append({'Model': NX[m], **{k: pm(xStat[m][k]) for k in xStat[m].columns}})
xTable = pd.DataFrame(rows); xTable.to_csv(f'{RES}/multipeng_v2_results.csv', index=False)
display(xTable.style.hide(axis='index').set_caption('MultiPENG v2 · context-aware ablation · unseen players · session level · mean ± std over seeds'))
_n, _c = dict(M_NAME), dict(M_COL); M_NAME.update(NX); M_COL.update(CX)
fig, ax = plt.subplots(1, 4, figsize=(20, 4.6), sharey=True)
for a, (k, ttl) in zip(ax, [('Eng F1', 'Engagement macro-F1'), ('Stress F1', 'Stress macro-F1'), ('State F1', 'Boredom / flow / anxiety macro-F1'), ('Direction Acc', 'Correct adaptation direction')]):
    hbar(a, X_ALL, [xStat[m][k].mean() for m in X_ALL], [xStat[m][k].std() for m in X_ALL], ttl)
show(fig, '09b_multipeng_v2_ablation')
M_NAME.clear(); M_NAME.update(_n); M_COL.clear(); M_COL.update(_c)
