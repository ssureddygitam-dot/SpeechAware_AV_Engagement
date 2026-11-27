"""Stage 5: Speech-aware audio-visual fusion model

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 5 | Speech-aware audio-visual fusion model
class SAAV(nn.Module):
    def __init__(s, mode, tasks, p=0.3):
        super().__init__()
        s.mode, s.tasks = mode, tasks
        s.pv = nn.Sequential(nn.LayerNorm(DV), nn.Dropout(p), nn.Linear(DV, D)); s.pa = nn.Sequential(nn.LayerNorm(DA), nn.Dropout(p), nn.Linear(DA, D))
        s.pos = nn.Parameter(torch.zeros(1, T, D)); nn.init.trunc_normal_(s.pos, std=0.02)
        mk = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2 * D, p, batch_first=True, norm_first=True), 1, enable_nested_tensor=False)
        s.tv, s.ta = mk(), mk()
        s.xatt = nn.MultiheadAttention(D, 4, dropout=p, batch_first=True)
        s.gate = nn.Sequential(nn.Linear(2 * D + DS, D), nn.GELU(), nn.Linear(D, D)); s.sp_bias = nn.Linear(DS, 1)
        s.cat = nn.Sequential(nn.Linear(2 * D, D), nn.GELU())
        s.norm = nn.LayerNorm(D); s.drop = nn.Dropout(p)
        s.head = nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks})
        s.hv = nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks}); s.ha = nn.ModuleDict({t: nn.Linear(D, 2) for t in tasks})

    def forward(s, v, a, sp):
        if s.training and s.mode not in ('video', 'audio'):
            a = a * (torch.rand(len(a), 1, 1, device=a.device) > 0.15).float()
        hv, ha = s.tv(s.pv(v) + s.pos), s.ta(s.pa(a) + s.pos)
        zv, za = hv.mean(1), ha.mean(1); g = torch.ones(len(v), 1, device=v.device)
        if s.mode == 'video':
            z = zv
        elif s.mode == 'audio':
            z = za
        elif s.mode == 'concat':
            z = s.cat(torch.cat([zv, za], 1))
        else:
            zc = s.xatt(hv, ha, ha, need_weights=False)[0].mean(1) + za
            if s.mode == 'proposed':
                g = torch.sigmoid(s.gate(torch.cat([zv, za, sp], 1)) + s.sp_bias(sp))
            z = zv + g * zc
        z = s.norm(z); zd = s.drop(z)
        return {t: s.head[t](zd) for t in s.tasks}, {t: s.hv[t](s.drop(zv)) for t in s.tasks}, {t: s.ha[t](s.drop(za)) for t in s.tasks}, g.mean(1), z


def pers_norm(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        m = groups == g; ax_ = tuple(range(X[m].ndim - 1))
        X[m] = (X[m] - X[m].mean(ax_)) / (X[m].std(ax_) + 1e-6)
    return X


def fit_fusion(path, mode, tasks, V, A, S, Y, tr, va, te, seed):
    if os.path.exists(path):
        return
    seed_all(seed); base = 'proposed' if mode == 'proposed_pers' else mode

    def prep(X):
        ax_ = tuple(range(X.ndim - 1)); mu, sd = X[tr].mean(ax_), X[tr].std(ax_) + 1e-6
        return torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    v, a, sp = prep(V), prep(A), prep(S); y = torch.tensor(Y, dtype=torch.long, device=dev)
    cw = {t: cls_weights(Y[tr, j]) for j, t in enumerate(tasks)}
    model = SAAV(base, tasks).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, FUS_EPOCHS)
    trt, best, best_state, bad = torch.tensor(tr, device=dev), (-1.0, 0.0), None, 0

    def loss_fn(out, idx):
        lg, lv, la = out[0], out[1], out[2]; L = 0
        for j, t in enumerate(tasks):
            L = L + F.cross_entropy(lg[t], y[idx, j], weight=cw[t], label_smoothing=0.05)
            if base not in ('video', 'audio'):
                L = L + 0.3 * (F.cross_entropy(lv[t], y[idx, j], weight=cw[t]) + F.cross_entropy(la[t], y[idx, j], weight=cw[t]))
        return L
    for ep in range(FUS_EPOCHS):
        model.train(); perm = trt[torch.randperm(len(trt), device=dev)]
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            loss = loss_fn(model(v[idx], a[idx], sp[idx]), idx)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            out = model(v[va], a[va], sp[va]); vl = -loss_fn(out, torch.tensor(va, device=dev)).item()
            f1 = float(np.mean([f1_score(Y[va, j], out[0][t].argmax(1).cpu().numpy(), average='macro') for j, t in enumerate(tasks)]))
        if (round(f1, 4), vl) > best:
            best, best_state, bad = (round(f1, 4), vl), {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= FUS_PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        out = model(v[te], a[te], sp[te])
    tsave(dict(model=best_state, val_f1=best[0], mode=mode, tasks=tasks), path.replace('.npz', '.pt'))
    np.savez(path.replace('.npz', '.tmp.npz'), te=te, gate=out[3].cpu().numpy(), z=out[4].cpu().numpy(), **{f'p_{t}': out[0][t].softmax(1)[:, 1].cpu().numpy() for t in tasks})
    os.replace(path.replace('.npz', '.tmp.npz'), path)


def run_cv(tag, modes, tasks, Vf, A, S, Y, folds, groups):
    os.makedirs(f'{RES}/{tag}', exist_ok=True)
    jobs = [(m, f, s) for m in modes for f in range(len(folds)) for s in SEEDS]
    Ap = None
    for m, f, s in tqdm(jobs, desc=f'{tag} fusion runs'):
        path = f'{RES}/{tag}/{m}_f{f}_s{s}.npz'
        if os.path.exists(path):
            continue
        tr, va, te = folds[f]; V_, A_ = Vf[f], A
        if m == 'proposed_pers':
            Ap = pers_norm(A, groups) if Ap is None else Ap
            V_, A_ = pers_norm(Vf[f], groups), Ap
        fit_fusion(path, m, tasks, V_, A_, S, Y, tr, va, te, s)


def lr_oof(X, Y, folds, tasks):
    o = {f'p_{t}': np.full(len(Y), np.nan) for t in tasks}
    for tr, va, te in folds:
        trv = np.concatenate([tr, va])
        for j, t in enumerate(tasks):
            o[f'p_{t}'][te] = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000)).fit(X[trv], Y[trv, j]).predict_proba(X[te])[:, 1]
    return o


def get_oof(tag, m, seed, n, tasks, nf, extra):
    if m == 'late':
        a, b = get_oof(tag, 'video', seed, n, tasks, nf, extra), get_oof(tag, 'audio', seed, n, tasks, nf, extra)
        return {f'p_{t}': (a[f'p_{t}'] + b[f'p_{t}']) / 2 for t in tasks}
    if m in extra:
        return extra[m]
    o = {f'p_{t}': np.full(n, np.nan) for t in tasks}; o['gate'] = np.full(n, np.nan); o['z'] = np.zeros((n, D), np.float32)
    for f in range(nf):
        r = np.load(f'{RES}/{tag}/{m}_f{f}_s{seed}.npz'); te = r['te']
        for t in tasks:
            o[f'p_{t}'][te] = r[f'p_{t}']
        o['gate'][te] = r['gate']; o['z'][te] = r['z']
    return o


def unit(p, u):
    return pd.Series(p).groupby(np.asarray(u)).mean().values


def scores(y, p):
    yh = (p >= 0.5).astype(int)
    return dict(Acc=accuracy_score(y, yh), F1=f1_score(y, yh, average='macro'), AUC=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan)


def pm(v):
    return f'{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}'


fig, ax = plt.subplots(figsize=(12.5, 3.6)); ax.axis('off'); ax.set_xlim(0, 12.5); ax.set_ylim(0, 3.6)


def box(x, y, w, h, txt, col, fc='#ffffff'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=col, lw=1.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=9, color=INK)


def arr(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2))


box(0.1, 2.3, 1.7, 0.9, 'Face frames\n8 per 3 s window', ORANGE); box(2.2, 2.3, 2.3, 0.9, 'Tri-colour transformer\nRGB · HSV · LUV + eye/mouth', ORANGE)
box(0.1, 0.4, 1.7, 0.9, "Child's voice\n16 kHz", AQUA); box(2.2, 0.4, 2.3, 0.9, 'WavLM encoder\n(frozen)', AQUA)
box(4.9, 2.3, 1.7, 0.9, 'Temporal\ntransformer', ORANGE); box(4.9, 0.4, 1.7, 0.9, 'Temporal\ntransformer', AQUA)
box(2.2, 1.45, 2.3, 0.6, 'Speech activity features', MUTED); box(7.0, 1.2, 2.2, 1.2, 'Speech-aware gate\n+ cross-attention\nz = v + g ⊙ a', BLUE, '#cde2fb')
box(9.7, 2.2, 2.6, 0.9, 'Engagement\n(GOLD · MultiPENG)', BLUE); box(9.7, 0.5, 2.6, 0.9, 'Stress → boredom / anxiety\n→ harder / keep / easier', BLUE)
for a_ in [(1.8, 2.75, 2.2, 2.75), (1.8, 0.85, 2.2, 0.85), (4.5, 2.75, 4.9, 2.75), (4.5, 0.85, 4.9, 0.85), (6.6, 2.75, 7.0, 2.1), (6.6, 0.85, 7.0, 1.5), (4.5, 1.75, 7.0, 1.8), (9.2, 2.0, 9.7, 2.6), (9.2, 1.6, 9.7, 1.0), (1.0, 1.3, 2.2, 1.7)]:
    arr(*a_)
ax.set_title('Speech-aware audio-visual model for direction-aware adaptation', loc='left')
show(fig, '04_model_architecture')
