"""Stage 6F: GOLD: published engagement-recognition architectures (same children, folds and seeds)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 6F | GOLD: published engagement-recognition architectures (same children, folds and seeds)
quiet(True)
from transformers import AutoModel, VideoMAEModel
BASE_DIR = f'{C_GOLD}/baselines'; os.makedirs(BASE_DIR, exist_ok=True); os.makedirs(f'{RES}/gold_base', exist_ok=True)
gW = G['W'][keep]


def img224(frames, mean, std):
    x = torch.from_numpy(np.ascontiguousarray(frames.reshape(-1, IMG, IMG, 3))).float().div(255).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


IMN = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.no_grad()
def feats_frames(name, X, bs=16):
    if name == 'r50':
        m = torchvision.models.resnet50(weights='IMAGENET1K_V2'); m.fc = nn.Identity(); norm = IMN
    else:
        m = AutoModel.from_pretrained('google/vit-base-patch16-224-in21k'); norm = ([0.5] * 3, [0.5] * 3)
    m = m.to(dev).eval(); out = []
    for i in tqdm(range(0, len(X), bs), desc=f'{name} features', leave=False):
        x = img224(X[i:i + bs], *norm).to(dev)
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            e = m(x) if name == 'r50' else m(pixel_values=x).last_hidden_state[:, 0]
        out.append(e.float().cpu().numpy().reshape(len(X[i:i + bs]), T, -1))
    del m
    return np.concatenate(out)


@torch.no_grad()
def feats_videomae(X, bs=4):
    m = VideoMAEModel.from_pretrained('MCG-NJU/videomae-base-finetuned-kinetics').to(dev).eval(); out = []
    rep = np.repeat(np.arange(T), 16 // T)
    for i in tqdm(range(0, len(X), bs), desc='VideoMAE features', leave=False):
        xb = X[i:i + bs][:, rep]
        x = img224(xb, *IMN).view(len(xb), len(rep), 3, 224, 224).to(dev)
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            out.append(m(pixel_values=x).last_hidden_state.float().mean(1).cpu().numpy())
    del m
    return np.concatenate(out)


@torch.no_grad()
def feats_speech(hf, wavs, bs=16):
    fe = AutoFeatureExtractor.from_pretrained(hf); m = AutoModel.from_pretrained(hf).to(dev).eval(); out = []
    for i in tqdm(range(0, len(wavs), bs), desc=f'{hf.split("/")[-1]} features', leave=False):
        b = fe([np.asarray(w, np.float32) for w in wavs[i:i + bs]], sampling_rate=SR, return_tensors='pt', padding=True)
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            h = m(b['input_values'].to(dev)).last_hidden_state.float()
        out.append(F.adaptive_avg_pool1d(h.transpose(1, 2), T).transpose(1, 2).cpu().numpy())
    del m
    return np.concatenate(out)


FEAT = {}
for nm, fn in [('r50', lambda: feats_frames('r50', gX)), ('vit', lambda: feats_frames('vit', gX)), ('vmae', lambda: feats_videomae(gX)),
               ('w2v', lambda: feats_speech('facebook/wav2vec2-base', gW)), ('hub', lambda: feats_speech('facebook/hubert-base-ls960', gW))]:
    fp = f'{BASE_DIR}/{nm}.npy'
    if not os.path.exists(fp):
        np.save(fp + '.tmp.npy', fn().astype(np.float16)); os.replace(fp + '.tmp.npy', fp)
    FEAT[nm] = np.load(fp).astype(np.float32)
FEAT['vmae+hub'] = np.concatenate([FEAT['vmae'], FEAT['hub'].mean(1)], 1)
if dev.type == 'cuda':
    torch.cuda.empty_cache()


class BaseHead(nn.Module):
    def __init__(s, kind, din, p=0.3):
        super().__init__(); s.kind = kind
        s.inp = nn.Sequential(nn.LayerNorm(din), nn.Dropout(p), nn.Linear(din, D), nn.GELU())
        if kind == 'lstm':
            s.seq = nn.LSTM(D, D // 2, batch_first=True, bidirectional=True)
        elif kind == 'tf':
            s.pos = nn.Parameter(torch.zeros(1, T, D)); nn.init.trunc_normal_(s.pos, std=0.02)
            s.seq = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, p, batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(D), nn.Dropout(p), nn.Linear(D, 2))

    def forward(s, x):
        h = s.inp(x)
        if h.dim() == 2:
            return s.out(h)
        h = s.seq(h)[0] if s.kind == 'lstm' else s.seq(h + s.pos) if s.kind == 'tf' else h
        return s.out(h.mean(1))


def fit_head(path, kind, X, tr, va, te, seed):
    if os.path.exists(path):
        return
    seed_all(seed); ax_ = tuple(range(X.ndim - 1)); mu, sd = X[tr].mean(ax_), X[tr].std(ax_) + 1e-6
    x = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev); y = torch.tensor(gY[:, 0], dtype=torch.long, device=dev)
    model = BaseHead(kind, X.shape[-1]).to(dev); cw = cls_weights(gY[tr, 0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FUS_EPOCHS)
    trt, best, best_state, bad = torch.tensor(tr, device=dev), (-1.0, -1e9), None, 0
    for ep in range(FUS_EPOCHS):
        model.train(); perm = trt[torch.randperm(len(trt), device=dev)]
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            loss = F.cross_entropy(model(x[idx]), y[idx], weight=cw, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            lg = model(x[va]); vl = -F.cross_entropy(lg, y[va], weight=cw).item()
            f1 = f1_score(gY[va, 0], lg.argmax(1).cpu().numpy(), average='macro')
        if (round(f1, 4), vl) > best:
            best, best_state, bad = (round(f1, 4), vl), {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= FUS_PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        p = model(x[te]).softmax(1)[:, 1].cpu().numpy()
    np.savez(path.replace('.npz', '.tmp.npz'), te=te, p=p); os.replace(path.replace('.npz', '.tmp.npz'), path)


BASES = {'r50lstm': ('ResNet-50 + BiLSTM (CNN-LSTM)', 'Video', 'r50', 'lstm'),
         'vittf': ('ViT-B/16 + temporal transformer', 'Video', 'vit', 'tf'),
         'videomae': ('VideoMAE-B (Kinetics-400)', 'Video', 'vmae', 'mlp'),
         'w2v': ('wav2vec 2.0-B + BiLSTM', 'Audio', 'w2v', 'lstm'),
         'hubert': ('HuBERT-B + BiLSTM', 'Audio', 'hub', 'lstm'),
         'avcat': ('VideoMAE + HuBERT, early fusion', 'Audio-visual', 'vmae+hub', 'mlp')}
if not done('gold_baselines'):
    for b_, (nm, ty, src, kind) in tqdm(list(BASES.items()), desc='published baselines'):
        for f in range(GOLD_FOLDS):
            for s in SEEDS:
                fit_head(f'{RES}/gold_base/{b_}_f{f}_s{s}.npz', kind, FEAT[src], *GF[f], s)
    mark('gold_baselines')


def base_oof(b_, s):
    p = np.full(len(yw), np.nan)
    for f in range(GOLD_FOLDS):
        r = np.load(f'{RES}/gold_base/{b_}_f{f}_s{s}.npz'); p[r['te']] = r['p']
    return p


bStat, bEns, rows = {}, {}, []
peF = (unit(gFinEns['proposed'], gVid) >= 0.5).astype(int)
for b_, (nm, ty, src, kind) in BASES.items():
    W_, V_, ps = [], [], []
    for s in SEEDS:
        p = base_oof(b_, s); ps.append(p); W_.append(scores(yw, p)); V_.append(scores(yv, unit(p, gVid)))
    bEns[b_] = np.mean(ps, 0); bStat[b_] = (pd.DataFrame(W_), pd.DataFrame(V_))
    o = (unit(bEns[b_], gVid) >= 0.5).astype(int); b, c = int(((peF == yv) & (o != yv)).sum()), int(((peF != yv) & (o == yv)).sum())
    rows.append({'Model': nm, 'Modality': ty, **{f'Window {k}': pm(bStat[b_][0][k]) for k in ['Acc', 'F1', 'AUC']}, **{f'Video {k}': pm(bStat[b_][1][k]) for k in ['Acc', 'F1', 'AUC']},
                 'McNemar p vs proposed': f'{binomtest(b, b + c, 0.5).pvalue:.3f}' if b + c else '1.000'})
rows.append({'Model': NFIN['proposed'], 'Modality': 'Audio-visual', **{f'Window {k}': pm(gFinStat['proposed'][0][k]) for k in ['Acc', 'F1', 'AUC']},
             **{f'Video {k}': pm(gFinStat['proposed'][1][k]) for k in ['Acc', 'F1', 'AUC']}, 'McNemar p vs proposed': '—'})
bTable = pd.DataFrame(rows); bTable.to_csv(f'{RES}/gold_published_baselines.csv', index=False)
display(bTable.style.hide(axis='index').set_caption('GOLD · published architectures vs proposed · unseen children · mean ± std over seeds'))

KB = list(BASES) + ['proposed']; NB = {**{k: v[0] for k, v in BASES.items()}, 'proposed': NFIN['proposed']}
CB = {'r50lstm': ORANGE, 'vittf': YELLOW, 'videomae': MAGENTA, 'w2v': AQUA, 'hubert': GREEN, 'avcat': VIOLET, 'proposed': BLUE}
SB = {**bStat, 'proposed': gFinStat['proposed']}; EB = {**bEns, 'proposed': gFinEns['proposed']}
_n, _c = dict(M_NAME), dict(M_COL); M_NAME.update(NB); M_COL.update(CB)
fig, ax = plt.subplots(1, 3, figsize=(17, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
hbar(ax[0], KB, [SB[m][1]['F1'].mean() for m in KB], [SB[m][1]['F1'].std() for m in KB], 'Video-level macro-F1')
hbar(ax[1], KB, [SB[m][1]['AUC'].mean() for m in KB], [SB[m][1]['AUC'].std() for m in KB], 'Video-level AUC'); ax[1].set_yticklabels([])
for m in KB:
    fpr, tpr, _ = roc_curve(yv, unit(EB[m], gVid)); ax[2].plot(fpr, tpr, color=M_COL[m], lw=2.6 if m == 'proposed' else 1.5, label=f'{M_NAME[m]} ({roc_auc_score(yv, unit(EB[m], gVid)):.2f})')
ax[2].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[2].set_xlabel('False positive rate'); ax[2].set_ylabel('True positive rate')
ax[2].set_title('ROC · video level (seed ensemble)', loc='left'); ax[2].legend(fontsize=7, loc='lower right')
show(fig, '07f_gold_published_baselines')
M_NAME.clear(); M_NAME.update(_n); M_COL.clear(); M_COL.update(_c)
