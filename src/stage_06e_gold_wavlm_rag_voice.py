"""Stage 6E: GOLD: WavLM-RAG voice encoder inside the speech-aware model

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6E | GOLD: WavLM-RAG voice encoder inside the speech-aware model
quiet(True)


class AttentiveStatsPool(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.score = nn.Sequential(nn.Linear(d, max(32, d // 2)), nn.Tanh(), nn.Linear(max(32, d // 2), 1))
        s.out = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))

    def forward(s, x):
        att = torch.softmax(s.score(x).squeeze(-1), -1); mu = (x * att.unsqueeze(-1)).sum(1)
        sd = torch.sqrt(((x - mu.unsqueeze(1)).pow(2) * att.unsqueeze(-1)).sum(1).clamp_min(1e-6))
        return s.out(torch.cat([mu, sd], -1))


class RagVoice(nn.Module):
    def __init__(s, d=192):
        super().__init__()
        s.wavlm = WavLMModel.from_pretrained('microsoft/wavlm-base-plus')
        s.wav_proj = nn.Sequential(nn.Linear(s.wavlm.config.hidden_size, d), nn.LayerNorm(d), nn.Dropout(0.2))
        s.wav_pool = AttentiveStatsPool(d); s.wav_head = nn.Linear(d, 3)

    def forward(s, x, m):
        h = s.wav_proj(s.wavlm(input_values=x, attention_mask=m).last_hidden_state)
        return h, s.wav_head(s.wav_pool(h))


def load_rag(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    st = ck
    for k in ['trainable_state', 'model_state_dict', 'state_dict', 'model']:
        if isinstance(ck, dict) and isinstance(ck.get(k), dict):
            st = ck[k]; break
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in st.items()}
    m = RagVoice(); own = m.state_dict()
    new = {k: v for k, v in st.items() if torch.is_tensor(v) and k in own and own[k].shape == v.shape}
    miss = [k for k in own if k.startswith(('wav_proj', 'wav_pool', 'wav_head')) and k not in new]
    if miss:
        raise RuntimeError(f'voice-branch tensors missing from checkpoint: {miss[:3]}')
    m.load_state_dict(new, strict=False)
    for p in m.parameters():
        p.requires_grad = False
    return m.eval(), len(new)


@torch.no_grad()
def rag_feats(model, wavs, device, bs=16):
    tok, pr = [], []
    for i in range(0, len(wavs), bs):
        b = FE([np.asarray(w, np.float32) for w in wavs[i:i + bs]], sampling_rate=SR, return_tensors='pt', padding=True, return_attention_mask=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            h, lg = model(b['input_values'].to(device), b['attention_mask'].to(device))
        tok.append(F.adaptive_avg_pool1d(h.float().transpose(1, 2), T).transpose(1, 2).cpu().numpy())
        pr.append(lg.float().softmax(-1).cpu().numpy())
    return np.concatenate(tok).astype(np.float32), np.concatenate(pr).astype(np.float32)


RAG_OK = False
if RAG_PATH:
    try:
        RAG_VOICE, RAG_LOADED = load_rag(RAG_PATH); RAG_VOICE = RAG_VOICE.to(dev); RAG_OK = True
    except Exception as ex:
        print('WavLM-RAG checkpoint could not be used:', ex)
print(f'WavLM-RAG voice encoder: {"loaded, " + str(RAG_LOADED) + " tensors" if RAG_OK else "not available -> final GOLD model uses generic WavLM"}')

if RAG_OK:
    tp, pp = f'{C_GOLD}/rag_tok.npy', f'{C_GOLD}/rag_prob.npy'
    if not (os.path.exists(tp) and os.path.exists(pp)):
        t_, p_ = rag_feats(RAG_VOICE, G['W'][keep].astype(np.float32), dev); np.save(tp, t_); np.save(pp, p_)
    gAo2, gPo2 = np.load(tp), np.load(pp)
    gS5 = np.concatenate([gS3, gPo2], 1).astype(np.float32)
    if not done('gold_v5_fusion'):
        try:
            SAAV, DS, DA = SAAV3, gS5.shape[1], gAo2.shape[2]
            run_cv('gold_v5_rag', G_MODES, ['eng'], gE, gAo2, gS5, gY, GF, gChild)
        finally:
            SAAV, DS, DA = SAAV_BASE, DS_BASE, DA_BASE
        mark('gold_v5_fusion')
    g5Extra = {'vad': lr_oof(gS3, gY, GF, ['eng']), 'rag': lr_oof(gPo2, gY, GF, ['eng'])}
    G5_ALL = ['rag', 'audio', 'vad', 'video', 'late', 'concat', 'nogate', 'v4', 'proposed']
    N5G = {**N4, 'rag': 'WavLM-RAG voice model alone (transfer)', 'audio': 'Voice only (WavLM-RAG encoder)', 'late': 'Late fusion', 'concat': 'Concat fusion',
           'nogate': 'Face + motion + voice, no gate', 'v4': 'Proposed with generic WavLM', 'proposed': 'Proposed: speech-aware gate + WavLM-RAG voice'}
    M_COL.update({'rag': GREEN, 'v4': '#86b6ef'})

    def g5p(m, s):
        if m == 'v4':
            return get_oof('gold_v4', 'proposed', s, len(yw), ['eng'], GOLD_FOLDS, {})['p_eng']
        return get_oof('gold_v5_rag', m, s, len(yw), ['eng'], GOLD_FOLDS, g5Extra)['p_eng']
    rows, g5Stat, g5Ens = [], {}, {}
    for m in G5_ALL:
        W_, V_, ps = [], [], []
        for s in SEEDS:
            p = g5p(m, s); ps.append(p); W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
        g5Ens[m] = np.mean(ps, 0); g5Stat[m] = (pd.DataFrame(W_), pd.DataFrame(V_))
        rows.append({'Model': N5G[m], **{f'Window {k}': pm(g5Stat[m][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(g5Stat[m][1][k]) for k in ['Acc', 'F1', 'AUC']}})
    pe5 = (unit(g5Ens['proposed'], gVid) >= 0.5).astype(int)
    for r, m in zip(rows, G5_ALL):
        o = (unit(g5Ens[m], gVid) >= 0.5).astype(int); b, c = int(((pe5 == yv) & (o != yv)).sum()), int(((pe5 != yv) & (o == yv)).sum())
        r['McNemar p vs proposed'] = '—' if m == 'proposed' else f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'
    g5Table = pd.DataFrame(rows); g5Table.to_csv(f'{RES}/gold_final_results.csv', index=False)
    display(g5Table.style.hide(axis='index').set_caption('GOLD final · tri-colour face + WavLM-RAG voice · unseen children · mean ± std over seeds'))

    _names = dict(M_NAME); M_NAME.update(N5G)
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.2), sharey=True)
    for a, k in zip(ax, ['Acc', 'F1', 'AUC']):
        hbar(a, G5_ALL, [g5Stat[m][1][k].mean() for m in G5_ALL], [g5Stat[m][1][k].std() for m in G5_ALL], {'Acc': 'Video-level accuracy', 'F1': 'Video-level macro-F1', 'AUC': 'Video-level AUC'}[k])
    show(fig, '05e_gold_final_model_comparison')
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    for a, m in zip(ax[:3], ['video', 'rag', 'proposed']):
        cm_plot(a, yv, (unit(g5Ens[m], gVid) >= 0.5).astype(int), ['Disengaged', 'Engaged'], M_NAME[m])
    for m in G5_ALL:
        fpr, tpr, _ = roc_curve(yv, unit(g5Ens[m], gVid)); ax[3].plot(fpr, tpr, color=M_COL[m], lw=2.6 if m == 'proposed' else 1.5, label=f'{M_NAME[m]} ({roc_auc_score(yv, unit(g5Ens[m], gVid)):.2f})')
    ax[3].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[3].set_xlabel('False positive rate'); ax[3].set_ylabel('True positive rate')
    ax[3].set_title('ROC · video level (seed ensemble)', loc='left'); ax[3].legend(fontsize=6.5, loc='lower right')
    show(fig, '06e_gold_final_confusion_roc')
    po5 = get_oof('gold_v5_rag', 'proposed', SEEDS[0], len(yw), ['eng'], GOLD_FOLDS, g5Extra)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c in [1, 0]:
        ax[0].hist(gPo2[yw == c, 0], bins=np.linspace(0, 1, 16), color=CLS_COL[c], alpha=0.75, edgecolor=SURF, linewidth=1, label=CLS_NAME[c])
    ax[0].set_xlabel('WavLM-RAG P(high engagement)'); ax[0].set_title('WavLM-RAG voice evidence on GOLD windows', loc='left'); ax[0].legend(); ax[0].grid(axis='x', visible=False)
    for c in [0, 1]:
        ax[1].scatter(gS3[yw == c, 0], po5['gate'][yw == c], s=22, color=CLS_COL[c], edgecolor=SURF, linewidth=0.6, alpha=0.85, label=CLS_NAME[c])
    ax[1].set_xlabel('Speech ratio in window'); ax[1].set_ylabel('Mean gate value (weight on voice)'); ax[1].set_title('Speech-aware gate · final model', loc='left'); ax[1].legend()
    pc = pd.DataFrame(dict(c=gChild, ok=((g5Ens['proposed'] >= 0.5).astype(int) == yw))).groupby('c').ok.mean().sort_values()
    ax[2].bar(range(len(pc)), pc.values, color=BLUE, width=0.72); ax[2].axhline(pc.mean(), color=INK2, lw=1, ls='--')
    ax[2].text(len(pc) - 0.5, pc.mean() + 0.02, f'mean {pc.mean():.2f}', ha='right', color=INK2, fontsize=9)
    ax[2].set_xticks([]); ax[2].set_xlabel('Children (sorted)'); ax[2].set_ylim(0, 1.08); ax[2].set_title('Window accuracy per unseen child · final model', loc='left'); ax[2].grid(axis='x', visible=False)
    show(fig, '07e_gold_final_rag_gate_children')
    M_NAME.clear(); M_NAME.update(_names)
    GF_TAG, gFinA, gFinS, gFinDA, gFinTable, gFinStat, gFinEns, NFIN, GFIN_ALL = 'gold_v5_rag', gAo2, gS5, gAo2.shape[2], g5Table, g5Stat, g5Ens, N5G, G5_ALL
else:
    display(g4Table.style.hide(axis='index').set_caption('GOLD final · unseen children · mean ± std over seeds'))
    GF_TAG, gFinA, gFinS, gFinDA, gFinTable, gFinStat, gFinEns, NFIN, GFIN_ALL = 'gold_v4', gA, gS3, DA_BASE, g4Table, g4Stat, g4Ens, N4, G_ALL
print('final GOLD model:', NFIN['proposed'], '| results tag:', GF_TAG)
