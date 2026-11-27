"""Stage 6D: GOLD: cross-fitted face evidence + motion + gated voice (generic WavLM)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6D | GOLD: cross-fitted face evidence + motion + gated voice (generic WavLM)
quiet(True)
@torch.no_grad()
def frame_logits(path, Xw, idx):
    model = TCCT(['eng']).to(dev); model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model']); model.eval(); out = []
    for x in DataLoader(FrameDS(Xw, idx), 128, shuffle=False, num_workers=2):
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            _, lg = model(x.to(dev))
        l = lg['eng'].float(); out.append((l[:, 1] - l[:, 0]).cpu().numpy())
    return np.concatenate(out).reshape(len(idx), T)


class SAAV3(nn.Module):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__(); s.mode, s.tasks = mode, tasks
        s.ev = nn.Sequential(nn.Linear(T, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.pa = nn.Sequential(nn.LayerNorm(DA), nn.Dropout(p), nn.Linear(DA, D)); s.pos = nn.Parameter(torch.zeros(1, T, D))
        s.ta = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, p, batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        s.act = nn.Sequential(nn.Linear(DS, D), nn.GELU(), nn.Dropout(p), nn.Linear(D, D))
        s.gate = nn.Sequential(nn.Linear(2 * D + DS, D), nn.GELU(), nn.Linear(D, D)); s.sp_bias = nn.Linear(DS, 1)
        s.cat = nn.Sequential(nn.Linear(2 * D, D), nn.GELU()); s.norm = nn.LayerNorm(D); s.drop = nn.Dropout(p)
        s.head, s.hv, s.ha = [nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks}) for _ in range(3)]

    def forward(s, v, a, sp):
        if s.training and s.mode not in ('video', 'audio'):
            a = a * (torch.rand(len(a), 1, 1, device=a.device) > 0.15).float()
        zv, za = s.ev(v), s.ta(s.pa(a) + s.pos).mean(1); g = torch.ones(len(v), 1, device=v.device)
        if s.mode == 'video':
            z = zv
        elif s.mode == 'audio':
            z = za
        elif s.mode == 'concat':
            z = s.cat(torch.cat([zv, za], 1))
        elif s.mode == 'nogate':
            z = zv + za + s.act(sp)
        else:
            g = torch.sigmoid(s.gate(torch.cat([zv, za, sp], 1)) + s.sp_bias(sp)); z = zv + g * za + s.act(sp)
        z = s.norm(z); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


gE = []
for f, (tr, va, te) in enumerate(GF):
    ep = f'{C_GOLD}/E_f{f}.npy'
    if not os.path.exists(ep):
        E = np.zeros((len(gY), T), np.float32); trv = np.concatenate([tr, va])
        E[te] = frame_logits(f'{CKPT}/gold_enc_f{f}.pt', gX, te)
        for k, (ri, hi) in enumerate(GroupKFold(4).split(trv, groups=gChild[trv])):
            rest, held = trv[ri], trv[hi]; itr, iva = inner_split(rest, gChild, 10 * f + k)
            p = f'{CKPT}/gold_encx_f{f}_k{k}.pt'; train_encoder(p, gX, gY, itr, iva, ['eng'], ENC_EPOCHS_GOLD)
            E[held] = frame_logits(p, gX, held)
        np.save(ep, E)
    gE.append(np.load(ep)); print(f'fold {f}: cross-fitted face evidence ready')
mark('gold_crossfit')

if not done('gold_v4_fusion'):
    try:
        SAAV, DS = SAAV3, gS3.shape[1]
        run_cv('gold_v4', G_MODES, ['eng'], gE, gA, gS3, gY, GF, gChild)
    finally:
        SAAV, DS = SAAV_BASE, DS_BASE
    mark('gold_v4_fusion')
g4Extra = {'vad': lr_oof(gS3, gY, GF, ['eng'])}
N4 = {**M_NAME, 'vad': 'Speech + motion activity only', 'video': 'Video only (cross-fitted tri-colour)', 'nogate': 'Video + motion + voice, no gate',
      'proposed': 'Proposed (cross-fitted, speech gate + motion)'}
rows, g4Stat, g4Ens = [], {}, {}
for m in G_ALL:
    W_, V_, ps = [], [], []
    for s in SEEDS:
        p = get_oof('gold_v4', m, s, len(yw), ['eng'], GOLD_FOLDS, g4Extra)['p_eng']; ps.append(p)
        W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    g4Ens[m] = np.mean(ps, 0); g4Stat[m] = (pd.DataFrame(W_), pd.DataFrame(V_))
    rows.append({'Model': N4[m], **{f'Window {k}': pm(g4Stat[m][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(g4Stat[m][1][k]) for k in ['Acc', 'F1', 'AUC']}})
pe4 = (unit(g4Ens['proposed'], gVid) >= 0.5).astype(int)
for r, m in zip(rows, G_ALL):
    o = (unit(g4Ens[m], gVid) >= 0.5).astype(int); b, c = int(((pe4 == yv) & (o != yv)).sum()), int(((pe4 != yv) & (o == yv)).sum())
    r['McNemar p vs proposed'] = '—' if m == 'proposed' else f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'
g4Table = pd.DataFrame(rows); g4Table.to_csv(f'{RES}/gold_v4_results.csv', index=False)
display(g4Table.style.hide(axis='index').set_caption('GOLD final · cross-fitted, no calibration · unseen children · mean ± std over seeds'))
_names = dict(M_NAME); M_NAME.update(N4)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 3.8), sharey=True)
for a, k in zip(ax, ['Acc', 'F1', 'AUC']):
    hbar(a, G_ALL, [g4Stat[m][1][k].mean() for m in G_ALL], [g4Stat[m][1][k].std() for m in G_ALL], {'Acc': 'Video-level accuracy', 'F1': 'Video-level macro-F1', 'AUC': 'Video-level AUC'}[k])
show(fig, '05d_gold_final_model_comparison')
fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
for a, m in zip(ax[:3], ['video', 'vad', 'proposed']):
    cm_plot(a, yv, (unit(g4Ens[m], gVid) >= 0.5).astype(int), ['Disengaged', 'Engaged'], M_NAME[m])
for m in G_ALL:
    fpr, tpr, _ = roc_curve(yv, unit(g4Ens[m], gVid)); ax[3].plot(fpr, tpr, color=M_COL[m], lw=2.6 if m == 'proposed' else 1.6, label=f'{M_NAME[m]} ({roc_auc_score(yv, unit(g4Ens[m], gVid)):.2f})')
ax[3].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[3].set_xlabel('False positive rate'); ax[3].set_ylabel('True positive rate')
ax[3].set_title('ROC · video level (seed ensemble)', loc='left'); ax[3].legend(fontsize=7, loc='lower right')
show(fig, '06d_gold_final_confusion_roc')
po4 = get_oof('gold_v4', 'proposed', SEEDS[0], len(yw), ['eng'], GOLD_FOLDS, g4Extra)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for c in [0, 1]:
    ax[0].scatter(gS3[yw == c, 0], po4['gate'][yw == c], s=22, color=CLS_COL[c], edgecolor=SURF, linewidth=0.6, alpha=0.85, label=CLS_NAME[c])
ax[0].set_xlabel('Speech ratio in window'); ax[0].set_ylabel('Mean gate value (weight on voice)'); ax[0].set_title('Speech gate · final GOLD model', loc='left'); ax[0].legend()
pc = pd.DataFrame(dict(c=gChild, ok=((g4Ens['proposed'] >= 0.5).astype(int) == yw))).groupby('c').ok.mean().sort_values()
ax[1].bar(range(len(pc)), pc.values, color=BLUE, width=0.72); ax[1].axhline(pc.mean(), color=INK2, lw=1, ls='--')
ax[1].text(len(pc) - 0.5, pc.mean() + 0.02, f'mean {pc.mean():.2f}', ha='right', color=INK2, fontsize=9)
ax[1].set_xticks([]); ax[1].set_xlabel('Children (sorted)'); ax[1].set_ylim(0, 1.08); ax[1].set_title('Window accuracy per unseen child · final model', loc='left'); ax[1].grid(axis='x', visible=False)
show(fig, '07d_gold_final_gate_children')
M_NAME.clear(); M_NAME.update(_names)
