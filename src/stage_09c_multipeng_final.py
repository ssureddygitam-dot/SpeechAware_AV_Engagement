"""Stage 9C: MultiPENG final: context-anchored reliability gates on every modality + nested fallback

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 9C | MultiPENG final: context-anchored reliability gates on every modality + nested fallback
quiet(False)
plt.rcParams.update({'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold'})
class SAAV5(nn.Module):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__(); s.mode, s.tasks = mode, tasks
        s.pv = nn.Sequential(nn.LayerNorm(DV), nn.Dropout(p), nn.Linear(DV, D))
        s.pa = nn.Sequential(nn.LayerNorm(DA), nn.Dropout(p), nn.Linear(DA, D))
        s.pos = nn.Parameter(torch.zeros(1, T, D)); nn.init.trunc_normal_(s.pos, std=0.02)
        mk = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, p, batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        s.tv, s.ta = mk(), mk()
        s.ctx = nn.Sequential(nn.Linear(CK, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.act = nn.Sequential(nn.Linear(NA, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.gates = nn.ModuleList([nn.Sequential(nn.Linear(2 * D, D), nn.GELU(), nn.Linear(D, 1)) for _ in range(3)])
        for gm in s.gates:
            nn.init.zeros_(gm[-1].weight); nn.init.constant_(gm[-1].bias, -3.0)
        s.norm, s.drop = nn.LayerNorm(D), nn.Dropout(p)
        s.head, s.hv, s.ha = [nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks}) for _ in range(3)]

    def forward(s, v, a, sp):
        act, c = sp[:, :NA], sp[:, NA:]
        zc = s.ctx(c); zv = s.tv(s.pv(v) + s.pos).mean(1); za = s.ta(s.pa(a) + s.pos).mean(1); zm = s.act(act)
        g = torch.zeros(len(v), 3, device=v.device)
        if s.mode == 'ctx':
            z = zc
        else:
            keep = (torch.rand(len(v), 3, device=v.device) > 0.2).float() if s.training else torch.ones(len(v), 3, device=v.device)
            g = torch.cat([torch.sigmoid(gm(torch.cat([zc.detach(), x], 1))) for gm, x in zip(s.gates, [zv, za, zm])], 1) * keep
            z = zc + g[:, 0:1] * zv + g[:, 1:2] * za + g[:, 2:3] * zm
        z = s.norm(z); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


Vp, Ap = pers_norm(mVg, mPid), pers_norm(mA, mPid)
S5 = np.concatenate([pers_norm(mAct, mPid), FX], 1).astype(np.float32)
if not done('mpeng_v3_fusion'):
    try:
        SAAV = SAAV5
        run_cv('mpeng_v3', ['ctx', 'proposed'], M_TASKS, [Vp] * MP_FOLDS, Ap, S5, mY, MF, mPid)
    finally:
        SAAV = SAAV_BASE
    mark('mpeng_v3_fusion')


def select_oof(seed):
    o, pick = {f'p_{t}': np.full(len(mY), np.nan) for t in M_TASKS}, []
    for f in range(MP_FOLDS):
        vf = {m: torch.load(f'{RES}/mpeng_v3/{m}_f{f}_s{seed}.pt', map_location='cpu', weights_only=False)['val_f1'] for m in ['ctx', 'proposed']}
        m = 'proposed' if vf['proposed'] >= vf['ctx'] else 'ctx'; pick.append(m)
        r = np.load(f'{RES}/mpeng_v3/{m}_f{f}_s{seed}.npz')
        for t in M_TASKS:
            o[f'p_{t}'][r['te']] = r[f'p_{t}']
    return o, pick


GET = {'flow': lambda s: x2Extra['flow'],
       'ctx': lambda s: get_oof('mpeng_v2', 'ctx', s, len(mY), M_TASKS, MP_FOLDS, {}),
       'audio': lambda s: get_oof('mpeng_v2', 'audio', s, len(mY), M_TASKS, MP_FOLDS, {}),
       'gated': lambda s: get_oof('mpeng_v3', 'proposed', s, len(mY), M_TASKS, MP_FOLDS, {}),
       'final': lambda s: select_oof(s)[0]}
N5 = {'flow': 'Flow theory (difficulty + skill)', 'ctx': 'Context only (neural)', 'audio': 'Context + voice',
      'gated': 'Proposed · reliability gates (no fallback)', 'final': 'Proposed · reliability gates + nested fallback'}
C5 = {'flow': RED, 'ctx': '#86b6ef', 'audio': AQUA,'gated': VIOLET, 'final': BLUE}
K5 = list(N5); rows, s5, e5, p5 = [], {}, {}, {}
for m in K5:
    R, pe_, ps_ = [], [], []
    for s in SEEDS:
        o = GET[m](s); e, st = unit(o['p_eng'], mSess), unit(o['p_str'], mSess); pe_.append(e); ps_.append(st)
        se, ss, ph = scores(ye, e), scores(ys, st), state_of(e, st)
        R.append({'Eng F1': se['F1'], 'Eng AUC': se['AUC'], 'Stress F1': ss['F1'], 'Stress AUC': ss['AUC'], 'State Acc': accuracy_score(yst, ph),
                  'State F1': f1_score(yst, ph, average='macro'), 'Direction Acc': float((ph[low_true] == yst[low_true]).mean())})
    s5[m] = pd.DataFrame(R); e5[m] = state_of(np.mean(pe_, 0), np.mean(ps_, 0)); p5[m] = (np.mean(pe_, 0), np.mean(ps_, 0))
    rows.append({'Model': N5[m], **{k: pm(s5[m][k]) for k in s5[m].columns}})
rng_b = np.random.RandomState(0); B = [rng_b.randint(0, len(yst), len(yst)) for _ in range(2000)]
for r, m in zip(rows, K5):
    ci = np.percentile([f1_score(yst[b], e5[m][b], average='macro') for b in B], [2.5, 97.5]); r['State F1 95% CI'] = f'[{ci[0]:.3f}, {ci[1]:.3f}]'
    for ref in ['flow', 'ctx']:
        a_, b_ = e5['final'] == yst, e5[ref] == yst; b, c = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
        r[f'final vs {ref}'] = f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if m == ref and b + c else ''
picks = [p for s in SEEDS for p in select_oof(s)[1]]
t5 = pd.DataFrame(rows); t5.to_csv(f'{RES}/multipeng_final_results.csv', index=False)
display(t5.style.hide(axis='index').set_caption('MultiPENG final · unseen players · session level · mean ± std over seeds'))
print(f'nested fallback chose the gated model in {picks.count("proposed")}/{len(picks)} fold-seed runs (context-only in the rest)')
_n, _c = dict(M_NAME), dict(M_COL); M_NAME.update(N5); M_COL.update(C5)
fig, ax = plt.subplots(1, 4, figsize=(20, 3.9), sharey=True)
for a, (k, ttl) in zip(ax, [('Eng F1', 'Engagement macro-F1'), ('Stress F1', 'Stress macro-F1'), ('State F1', 'Boredom / flow / anxiety macro-F1'), ('Direction Acc', 'Correct adaptation direction')]):
    hbar(a, K5, [s5[m][k].mean() for m in K5], [s5[m][k].std() for m in K5], ttl)
show(fig, '09c_multipeng_final_model_comparison')
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
cm_plot(ax[0], yst, e5['flow'], STATE_NAME, 'Flow theory'); cm_plot(ax[1], yst, e5['final'], STATE_NAME, 'Proposed (final)')
okf = e5['flow'][low_true] == yst[low_true]; okp = e5['final'][low_true] == yst[low_true]
ax[2].bar(['Always easier', 'Always harder', 'Flow theory', 'Proposed'], [float((yst[low_true] == 2).mean()), float((yst[low_true] == 0).mean()), okf.mean(), okp.mean()],
          color=[MUTED, MUTED, RED, BLUE], width=0.62)
for i, v in enumerate([float((yst[low_true] == 2).mean()), float((yst[low_true] == 0).mean()), okf.mean(), okp.mean()]):
    ax[2].text(i, v + 0.02, f'{v:.2f}', ha='center')
ax[2].set_ylim(0, 1.05); ax[2].set_title('Right adaptation for disengaged sessions', loc='left'); ax[2].grid(axis='x', visible=False)
show(fig, '10c_multipeng_final_adaptation')

# ---- face-level view: what the final model predicts for unseen players (session level) ----
sess_ids = np.unique(mSess)
sess_pid = pd.Series(mPid).groupby(mSess).first().loc[sess_ids].values
mid_win = pd.Series(np.arange(len(mSess))).groupby(mSess).apply(lambda s: int(s.values[len(s) // 2])).loc[sess_ids].values
pred5, (pe5, ps5) = e5['final'], p5['final']


def pick_distinct(idx, k):
    out, seen = [], set()
    for i in idx[np.unique(np.linspace(0, len(idx) - 1, min(len(idx), 6 * k)).astype(int))] if len(idx) else []:
        if sess_pid[i] not in seen:
            out.append(int(i)); seen.add(sess_pid[i])
        if len(out) == k:
            break
    return out


fig = plt.figure(figsize=(15.5, 11.2)); gsf = fig.add_gridspec(3, 6, wspace=0.14, hspace=0.62)
for r_ in range(3):
    ok_ = np.where((yst == r_) & (pred5 == r_))[0]; bad_ = np.where((yst == r_) & (pred5 != r_))[0]
    for j, i in enumerate(pick_distinct(ok_, 4) + pick_distinct(bad_, 2)):
        a = fig.add_subplot(gsf[r_, j]); _img_ax(a, mX[mid_win[i], T // 2], ST_COL[pred5[i]])
        for sp_ in a.spines.values():
            sp_.set_linewidth(4)
        good = pred5[i] == yst[i]
        a.set_title(f'{"Correct" if good else "Wrong"} · predicted {STATE_NAME[pred5[i]]}', fontsize=9.5, color=GREEN if good else RED)
        a.set_xlabel(f'player {sess_pid[i]}\nP(eng) {pe5[i]:.2f} · P(stress) {ps5[i]:.2f}\n→ {ACTION[pred5[i]].lower()}', fontsize=8.5, color=INK)
        if j == 0:
            a.set_ylabel(f'True\n{STATE_NAME[r_]}', rotation=0, ha='right', va='center', fontsize=12, color=ST_COL[r_], labelpad=14)
fig.suptitle('MultiPENG · unseen players · learner state predicted from face + voice + game context (border = predicted state)', x=0.01, ha='left', fontsize=12.5)
fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.06)
show(fig, '10d_multipeng_face_predictions', tight=False)
M_NAME.clear(); M_NAME.update(_n); M_COL.clear(); M_COL.update(_c)
