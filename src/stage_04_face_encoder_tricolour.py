"""Stage 4: Tri-colour composite transformer (face encoder)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 4 | Tri-colour composite transformer (face encoder)
class FrameDS(Dataset):
    def __init__(s, Xw, widx, Y=None, train=False):
        s.X, s.w, s.Y, s.train = Xw, np.asarray(widx), Y, train

    def __len__(s):
        return len(s.w) * T

    def __getitem__(s, i):
        w = s.w[i // T]; im = s.X[w, i % T]
        if s.train:
            if random.random() < 0.5:
                im = im[:, ::-1]
            im = np.clip(im.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20), 0, 255).astype(np.uint8)
            M = np.float32([[1, 0, random.randint(-6, 6)], [0, 1, random.randint(-6, 6)]])
            im = cv2.warpAffine(np.ascontiguousarray(im), M, (IMG, IMG), borderMode=cv2.BORDER_REFLECT)
        im = np.ascontiguousarray(im)
        x = np.concatenate([im, cv2.cvtColor(im, cv2.COLOR_RGB2HSV), cv2.cvtColor(im, cv2.COLOR_RGB2LUV)], 2)
        x = torch.from_numpy(x).permute(2, 0, 1).float() / 255.0
        return (x, torch.from_numpy(s.Y[w])) if s.Y is not None else x


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))


class ColourStream(nn.Module):
    def __init__(s):
        super().__init__()
        s.norm = nn.BatchNorm2d(3)
        if PRETRAINED_STEM:
            r = torchvision.models.resnet18(weights='IMAGENET1K_V1')
            s.f = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        else:
            s.f = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        s.pool = nn.AdaptiveAvgPool2d(7)

    def forward(s, x):
        return s.pool(s.f(s.norm(x))).flatten(2).transpose(1, 2)


class LocalBranch(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(s, x):
        return s.f(x)


class TCCT(nn.Module):
    def __init__(s, tasks):
        super().__init__()
        s.streams = nn.ModuleList([ColourStream() for _ in range(3)])
        s.stream_emb = nn.Parameter(torch.zeros(3, 1, 128)); s.pos = nn.Parameter(torch.zeros(1, 49, 128)); s.cls = nn.Parameter(torch.zeros(1, 1, 128))
        nn.init.trunc_normal_(s.stream_emb, std=0.02); nn.init.trunc_normal_(s.pos, std=0.02); nn.init.trunc_normal_(s.cls, std=0.02)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, 0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        s.eye, s.mouth = LocalBranch(), LocalBranch()
        s.fc = nn.Sequential(nn.Linear(256, DV), nn.LayerNorm(DV), nn.GELU(), nn.Dropout(0.3))
        s.heads = nn.ModuleDict({t: nn.Linear(DV, 2) for t in tasks})

    def forward(s, x):
        tok = torch.cat([st(x[:, 3 * i:3 * i + 3]) + s.pos + s.stream_emb[i] for i, st in enumerate(s.streams)], 1)
        g = s.tr(torch.cat([s.cls.expand(len(x), -1, -1), tok], 1))[:, 0]
        loc = torch.cat([s.eye(x[:, :3, 22:58, 8:104]), s.mouth(x[:, :3, 66:106, 20:92])], 1)
        e = s.fc(torch.cat([g, loc], 1))
        return e, {t: h(e) for t, h in s.heads.items()}


def cls_weights(y):
    c = np.bincount(y, minlength=2).astype(np.float32)
    return torch.tensor(c.sum() / (2 * np.maximum(c, 1)), dtype=torch.float32, device=dev)


def train_encoder(path, Xw, Yw, tr, va, tasks, epochs, init=None, bs=64):
    if os.path.exists(path):
        return torch.load(path, map_location='cpu', weights_only=False)['hist']
    seed_all(0); last = path + '.last'
    model = TCCT(tasks).to(dev)
    if init:
        st = torch.load(init, map_location='cpu', weights_only=False)['model']
        model.load_state_dict({k: v for k, v in st.items() if not k.startswith('heads.')}, strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4 if PRETRAINED_STEM else 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=dev.type == 'cuda')
    start, best, hist, best_state = 0, -1.0, [], None
    if os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start, best, hist, best_state = ck['ep'] + 1, ck['best'], ck['hist'], ck['best_state']
    cw = {t: cls_weights(Yw[tr, j]) for j, t in enumerate(tasks)}
    dl = DataLoader(FrameDS(Xw, tr, Yw, True), bs, shuffle=True, num_workers=2, drop_last=True)
    dv_ = DataLoader(FrameDS(Xw, va, Yw, False), 128, shuffle=False, num_workers=2)
    for ep in range(start, epochs):
        model.train(); tl, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
                _, lg = model(x)
                loss = sum(F.cross_entropy(lg[t].float(), y[:, j], weight=cw[t], label_smoothing=0.1) for j, t in enumerate(tasks))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step(); model.eval(); P = {t: [] for t in tasks}
        with torch.no_grad():
            for x, y in dv_:
                with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
                    _, lg = model(x.to(dev))
                for t in tasks:
                    P[t].append(lg[t].float().softmax(1)[:, 1].cpu().numpy())
        f1 = float(np.mean([f1_score(Yw[va, j], (np.concatenate(P[t]).reshape(len(va), T).mean(1) >= 0.5).astype(int), average='macro') for j, t in enumerate(tasks)]))
        hist.append(dict(ep=ep, loss=tl / max(nb, 1), f1=f1))
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        tsave(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep, best=best, hist=hist, best_state=best_state), last)
    tsave(dict(model=best_state, hist=hist, best=best), path)
    if os.path.exists(last):
        os.remove(last)
    return hist


@torch.no_grad()
def embed(path, Xw, tasks):
    model = TCCT(tasks).to(dev); model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model']); model.eval()
    out = []
    for x in DataLoader(FrameDS(Xw, np.arange(len(Xw))), 128, shuffle=False, num_workers=2):
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            e, _ = model(x.to(dev))
        out.append(e.float().cpu().numpy())
    return np.concatenate(out).reshape(len(Xw), T, DV).astype(np.float32)


def inner_split(tr, groups, seed):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, groups=groups[tr]))
    return tr[a], tr[b]


keep = np.where(G['y'] >= 0)[0]
gX, gA, gS = G['X'][keep], G['A'][keep].astype(np.float32), G['S'][keep]
gY, gChild, gVid = G['y'][keep].reshape(-1, 1).astype(np.int64), G['child'][keep], G['vid'][keep]
kids = np.unique(gChild); rng = np.random.RandomState(7); fold_of = dict(zip(rng.permutation(kids), np.arange(len(kids)) % GOLD_FOLDS))
gfold = np.array([fold_of[c] for c in gChild])
GF = []
for f in range(GOLD_FOLDS):
    tr, va = inner_split(np.where(gfold != f)[0], gChild, f)
    GF.append((tr, va, np.where(gfold == f)[0]))

gV, gHist = [], []
for f, (tr, va, te) in enumerate(GF):
    p = f'{CKPT}/gold_enc_f{f}.pt'; vp = f'{C_GOLD}/V_f{f}.npy'
    gHist.append(train_encoder(p, gX, gY, tr, va, ['eng'], ENC_EPOCHS_GOLD))
    if not os.path.exists(vp):
        np.save(vp, embed(p, gX, ['eng']))
    gV.append(np.load(vp)); print(f'fold {f}: encoder ready | best val F1 {max(h["f1"] for h in gHist[-1]):.3f}')
allidx = np.arange(len(gY)); tr, va = inner_split(allidx, gChild, 99)
gHistFull = train_encoder(f'{CKPT}/gold_enc_full.pt', gX, gY, tr, va, ['eng'], ENC_EPOCHS_GOLD)
mark('gold_encoders')

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); fc = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET]
for f, h in enumerate(gHist):
    ax[0].plot([x['loss'] for x in h], color=fc[f % 7], label=f'Fold {f + 1}'); ax[1].plot([x['f1'] for x in h], color=fc[f % 7], label=f'Fold {f + 1}')
ax[0].set_title('Tri-colour encoder · training loss', loc='left'); ax[1].set_title('Tri-colour encoder · validation macro-F1 (unseen children)', loc='left')
for a in ax:
    a.set_xlabel('Epoch')
ax[1].legend(ncol=GOLD_FOLDS, loc='lower right', fontsize=8)
show(fig, '03_gold_encoder_curves')
