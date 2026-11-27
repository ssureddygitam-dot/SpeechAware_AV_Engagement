"""Stage 11: Real-time engagement module + closed-loop learning activity (GOLD streaming replay, unseen children)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 11 | Real-time engagement module + closed-loop learning activity (GOLD streaming replay, unseen children)
quiet(False)
plt.rcParams.update({'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold'})
import copy
RT_MARK = 'realtime_replay' if GF_TAG == 'gold_v4' else f'realtime_replay_{GF_TAG}'
RT = f'{RES}/realtime' if GF_TAG == 'gold_v4' else f'{RES}/realtime_{GF_TAG}'; os.makedirs(RT, exist_ok=True)
DS_RT, DA_RT = gFinS.shape[1], gFinDA
VM_FINAL = globals().get('VM_FINAL', False); _VMC = {}
PARTS = ['face_crop', 'face_encoder'] + (['video_encoder'] if VM_FINAL else []) + ['voice_encoder', 'activity', 'fusion']
P_NAME = {'face_crop': 'Face detection + crop', 'face_encoder': 'Tri-colour face encoder', 'video_encoder': 'VideoMAE video encoder', 'voice_encoder': 'WavLM-RAG voice encoder' if RAG_OK else 'WavLM voice encoder',
          'activity': 'Speech + motion activity', 'fusion': 'Speech-aware gated fusion'}
P_COL = {'face_crop': MUTED, 'face_encoder': ORANGE, 'video_encoder': VIOLET,'voice_encoder': AQUA, 'activity': YELLOW, 'fusion': BLUE}
LS_NAME, LS_ACT, LS_COL = ['Boredom', 'Flow', 'Anxiety'], ['Make harder', 'Keep level', 'Make easier'], [YELLOW, BLUE, RED]
DEV_NAME = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'
_WCPU = None


def tri(frames):
    x = np.stack([np.concatenate([im, cv2.cvtColor(im, cv2.COLOR_RGB2HSV), cv2.cvtColor(im, cv2.COLOR_RGB2LUV)], 2) for im in frames])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0


@torch.no_grad()
def voice_tokens(model, w, device):
    x = torch.tensor(np.asarray(w, np.float32)[None])
    if getattr(FE, 'do_normalize', False):
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        h = model(x.to(device), output_hidden_states=True).hidden_states
    h = torch.stack(h[-4:]).mean(0).float()
    return F.adaptive_avg_pool1d(h.transpose(1, 2), T).transpose(1, 2).cpu().numpy().astype(np.float16).astype(np.float32)


def detect_box(frs, prev=None):
    H, W = frs[0].shape[:2]; bx = []
    for fr in frs:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); sc = 480 / max(g.shape); g = cv2.resize(g, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        d = HAAR.detectMultiScale(g, 1.1, 5, minSize=(24, 24))
        if len(d):
            x, y, w, h = max(d, key=lambda b: b[2] * b[3]); bx.append([x / sc, y / sc, w / sc, h / sc])
    if not bx and prev is not None:
        return prev
    if bx:
        x, y, w, h = np.median(bx, 0); cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.3
    else:
        cx, cy, s = W / 2, H / 2, min(W, H) * 0.7
    s = int(max(8, min(s, W, H)))
    return int(max(0, min(cx - s / 2, W - s))), int(max(0, min(cy - s / 2, H - s))), s


class EngagementModule:
    def __init__(s, f, device):
        global DS, DA, _WCPU
        s.dev, tr = device, GF[f][0]
        s.enc = TCCT(['eng']); s.enc.load_state_dict(torch.load(f'{CKPT}/gold_enc_f{f}.pt', map_location='cpu', weights_only=False)['model'])
        s.enc = s.enc.to(device).eval()
        src = RAG_VOICE if RAG_OK else WAVLM
        if device.type == dev.type:
            s.wavlm = src
        else:
            if _WCPU is None:
                _WCPU = copy.deepcopy(src).cpu().eval()
            s.wavlm = _WCPU
        st = lambda X: (X[tr].mean(tuple(range(X.ndim - 1))), X[tr].std(tuple(range(X.ndim - 1))) + 1e-6)
        s.nE, s.nA, s.nS = st(gV6[f] if VM_FINAL else gE[f]), st(gFinA), st(gFinS)
        if VM_FINAL:
            if device.type not in _VMC:
                _VMC[device.type] = VideoMAEModel.from_pretrained('MCG-NJU/videomae-base-finetuned-kinetics').to(device).eval()
            s.vmae = _VMC[device.type]
        _ds, _da, DS, DA = DS, DA, DS_RT, DA_RT
        try:
            s.fus = []
            for sd in SEEDS:
                m = (SAAV6 if VM_FINAL else SAAV3)('proposed', ['eng'])
                m.load_state_dict(torch.load(f'{RES}/{GF_TAG}/proposed_f{f}_s{sd}.pt', map_location='cpu', weights_only=False)['model'])
                s.fus.append(m.to(device).eval())
        finally:
            DS, DA = _ds, _da
        for _ in range(2):
            s.step(np.zeros((T, IMG, IMG, 3), np.uint8), np.zeros(int(WIN * SR), np.float32), np.zeros(4, np.float32))

    def sync(s):
        if s.dev.type == 'cuda':
            torch.cuda.synchronize()

    @torch.no_grad()
    def step(s, frames, wav, sp):
        t0 = time.perf_counter()
        with torch.autocast(device_type=s.dev.type, enabled=s.dev.type == 'cuda'):
            _, lg = s.enc(tri(frames).to(s.dev))
        l = lg['eng'].float(); e = (l[:, 1] - l[:, 0]).cpu().numpy()[None]; s.sync(); t1 = time.perf_counter(); tv = {}
        if VM_FINAL:
            rep = np.repeat(np.arange(T), 16 // T)
            x = img224(frames[rep], *IMN).view(1, len(rep), 3, 224, 224).to(s.dev)
            with torch.autocast(device_type=s.dev.type, enabled=s.dev.type == 'cuda'):
                vm = s.vmae(pixel_values=x).last_hidden_state.float().mean(1).cpu().numpy()
            e = np.concatenate([e, vm.astype(np.float16).astype(np.float32)], 1); s.sync(); t1b = time.perf_counter(); tv = {'video_encoder': 1e3 * (t1b - t1)}; t1 = t1b
        if RAG_OK:
            a, pr = rag_feats(s.wavlm, [wav], s.dev); extra = [pr[0]]
        else:
            a, extra = voice_tokens(s.wavlm, wav, s.dev), []
        s.sync(); t2 = time.perf_counter()
        act = np.concatenate([sp, motion_feats(frames[None])[0]] + extra)[None].astype(np.float32); t3 = time.perf_counter()
        q = lambda X, n: torch.tensor((X - n[0]) / n[1], dtype=torch.float32, device=s.dev)
        E, A, S = q(e, s.nE), q(a, s.nA), q(act, s.nS)
        outs = [m(E, A, S) for m in s.fus]
        p = float(np.mean([o[0]['eng'].softmax(1)[0, 1].item() for o in outs])); g = float(np.mean([o[3][0].item() for o in outs]))
        s.sync(); t4 = time.perf_counter()
        return p, g, dict(face_encoder=1e3 * (t1 - t0) - tv.get('video_encoder', 0.0), **tv, voice_encoder=1e3 * (t2 - t1), activity=1e3 * (t3 - t2), fusion=1e3 * (t4 - t3))


def stream_video(path, mod, refresh=4):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = load_audio(path); has_a = len(w) > 0
    buf, box, rows, i, t_end = {}, None, [], 0, WIN
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        buf[i] = fr; i += 1
        if i / fps + 1e-9 < t_end:
            continue
        t0 = t_end - WIN
        idx = np.clip(((t0 + (np.arange(T) + 0.5) / T * WIN) * fps).astype(int), 0, i - 1)
        c0 = time.perf_counter()
        if box is None or len(rows) % refresh == 0:
            box = detect_box([buf[idx[T // 2]]], box)
        x0, y0, sz = box
        frames = np.stack([cv2.cvtColor(cv2.resize(buf[j][y0:y0 + sz, x0:x0 + sz], (IMG, IMG), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for j in idx])
        c1 = time.perf_counter()
        if has_a:
            a0 = max(0.0, t_end - 30.0); db, zcr, mask = frame_feats(w[int(a0 * SR):int(t_end * SR)])
            sp, seg = win_sp(db, zcr, mask, t0 - a0, t_end - a0), cut(w, t0)
        else:
            sp, seg = np.zeros(4, np.float32), np.zeros(int(WIN * SR), np.float32)
        c2 = time.perf_counter()
        p, g, tm = mod.step(frames, seg, sp)
        tm['face_crop'] = 1e3 * (c1 - c0); tm['activity'] += 1e3 * (c2 - c1)
        rows.append(dict(t=t_end, p=p, gate=g, speech=float(sp[0]), **tm))
        for j in [k for k in buf if k < idx[0]]:
            del buf[j]
        t_end += HOP
    cap.release()
    return pd.DataFrame(rows)


if not done(RT_MARK):
    mods = {}
    for vi, r in enumerate(tqdm(list(GT.itertuples()), desc=f'Streaming replay ({DEV_NAME})')):
        out = f'{RT}/{r.name}.csv'
        if os.path.exists(out):
            continue
        f = fold_of.get(r.child, 0)
        if f not in mods:
            mods[f] = EngagementModule(f, dev)
        df = stream_video(r.path, mods[f]).assign(vid=vi, child=r.child, cls=r.cls, fold=f)
        df.to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    del mods
    open(f'{RT}/device.txt', 'w').write(DEV_NAME)
    mark(RT_MARK)
if os.path.exists(f'{RT}/device.txt'):
    DEV_NAME = open(f'{RT}/device.txt').read().strip()   # label = GPU the cached timings were measured on
else:
    DEV_NAME = 'Tesla T4'   # cached timings from the first run were measured on a Tesla T4
    open(f'{RT}/device.txt', 'w').write(DEV_NAME)

cpu_path = f'{RT}/cpu_latency.csv'
if not os.path.exists(cpu_path):
    cm_ = EngagementModule(0, torch.device('cpu'))
    sel = GT[GT.child.map(lambda c: fold_of.get(c, -1) == 0)].head(4)
    pd.concat([stream_video(r.path, cm_) for r in tqdm(list(sel.itertuples()), desc='Streaming replay (CPU)')]).to_csv(cpu_path, index=False)
    del cm_

RTD = pd.concat([pd.read_csv(f'{RT}/{r.name}.csv') for r in GT.itertuples()], ignore_index=True)
CPU = pd.read_csv(cpu_path)
for d_ in [RTD, CPU]:
    d_['total'] = d_[PARTS].sum(1)
BUDGET = HOP * 1000
lat = []
for nm, d_ in [(DEV_NAME, RTD), ('CPU only', CPU)]:
    lat.append({'Device': nm, 'Windows timed': len(d_), **{P_NAME[k] + ' (ms)': f'{d_[k].mean():.1f}' for k in PARTS},
                'Total mean (ms)': f'{d_.total.mean():.1f}', 'Total p95 (ms)': f'{d_.total.quantile(0.95):.1f}',
                'Real-time factor': f'{d_.total.mean() / BUDGET:.3f}', 'Windows / s': f'{1000 / d_.total.mean():.1f}',
                'Real time (p95 < 1.5 s hop)': 'Yes' if d_.total.quantile(0.95) < BUDGET else 'No'})
rtTable = pd.DataFrame(lat); rtTable.to_csv(f'{RES}/realtime_latency.csv', index=False)
display(rtTable.style.hide(axis='index').set_caption('Real-time latency per 3 s window (new decision every 1.5 s)'))

off = pd.Series(gFinEns['proposed']).groupby(gVid).mean()
on = RTD[RTD['cls'] != 'PE'].groupby('vid').p.mean()
cv_ = off.index.intersection(on.index)
yvid = GT.loc[cv_, 'cls'].map({'E': 1, 'D': 0}).values.astype(int)
po_, ps_ = off.loc[cv_].values, on.loc[cv_].values
sTable = pd.DataFrame([{'Pipeline': 'Offline (whole video)', **{k: f'{v:.3f}' for k, v in scores(yvid, po_).items()}},
                       {'Pipeline': 'Streaming module (causal, 1.5 s updates)', **{k: f'{v:.3f}' for k, v in scores(yvid, ps_).items()}}])
sTable['Agreement with offline'] = ['—', f'{np.mean((po_ >= 0.5) == (ps_ >= 0.5)):.3f}']
sTable['Pearson r'] = ['—', f'{np.corrcoef(po_, ps_)[0, 1]:.3f}']
sTable.to_csv(f'{RES}/realtime_vs_offline.csv', index=False)
display(sTable.style.hide(axis='index').set_caption('GOLD · unseen children · video level · streaming vs offline'))


class DifficultyController:
    def __init__(s, level=3, n_levels=5, alpha=0.6, hi=0.55, lo=0.45, acc_hi=0.7, cooldown=2):
        s.level, s.n, s.alpha, s.hi, s.lo, s.acc_hi, s.cool = level, n_levels, alpha, hi, lo, acc_hi, cooldown
        s.ema, s.eng, s.wait = None, True, 0

    def update(s, p, recent_acc):
        s.ema = p if s.ema is None else s.alpha * p + (1 - s.alpha) * s.ema
        s.eng = True if s.ema >= s.hi else False if s.ema <= s.lo else s.eng
        state = 1 if s.eng else (0 if recent_acc >= s.acc_hi else 2)
        if s.wait > 0:
            s.wait -= 1
        elif state != 1:
            new = int(np.clip(s.level + (1 if state == 0 else -1), 1, s.n))
            if new != s.level:
                s.level, s.wait = new, s.cool
        return state, s.level


def run_session(c, src):
    seq = pd.concat([RTD[(RTD.child == c) & (RTD['cls'] == k)].sort_values('t') for k in ['E', 'D']], ignore_index=True)
    truth = (seq['cls'] == 'E').astype(float).values
    rs = np.random.RandomState(int(c)); skill = rs.uniform(1.5, 4.5); u = rs.rand(len(seq))
    ctl, ans, rec = DifficultyController(), [], []
    for k in range(len(seq)):
        pin = float(seq.p.values[k]) if src == 'module' else truth[k]
        state, lvl = ctl.update(pin, np.mean(ans[-3:]) if ans else 0.5)
        ans.append(float(u[k] < 1 / (1 + np.exp(1.5 * (lvl - skill)))))
        rec.append(dict(k=k, time=WIN + k * HOP, p=pin, ema=ctl.ema, engaged=ctl.eng, state=state, level=lvl, correct=ans[-1], true=truth[k]))
    return pd.DataFrame(rec), int((truth == 1).sum())


both = sorted(c for c, g_ in GT.groupby('child') if {'E', 'D'} <= set(g_['cls']))
crow, SESS_RT = [], {}
for c in both:
    mo, nE = run_session(c, 'module'); orc, _ = run_session(c, 'oracle'); SESS_RT[c] = (mo, orc, nE)
    dD = mo.iloc[nE:]; hit = np.where(~dD.engaged.values)[0]
    crow.append(dict(child=c, fold=fold_of.get(c, -1), windows=len(mo), engaged_acc=float((mo.engaged == (mo.true == 1)).mean()),
                     false_alarm=float((~mo.engaged.iloc[:nE]).mean()), detected=bool(len(hit)),
                     delay=WIN + hit[0] * HOP if len(hit) else np.nan, state_agree=float((mo.state == orc.state).mean()),
                     action_agree=float((np.sign(mo.level.diff().fillna(0)) == np.sign(orc.level.diff().fillna(0))).mean()),
                     changes_min=float((mo.level.diff().fillna(0) != 0).sum() / ((len(mo) * HOP + WIN) / 60))))
CR = pd.DataFrame(crow); CR.to_csv(f'{RES}/realtime_controller_per_child.csv', index=False)
cTable = pd.DataFrame([
    {'Metric': 'Engaged / disengaged decided correctly (per 1.5 s step)', 'Value': pm(CR.engaged_acc)},
    {'Metric': 'False alarms while child is engaged', 'Value': pm(CR.false_alarm)},
    {'Metric': 'Disengagement detected after switch', 'Value': f'{CR.detected.mean():.0%} of children'},
    {'Metric': 'Time to detect disengagement (s, from onset)', 'Value': f'{CR.delay.median():.1f} median · {CR.delay.mean():.1f} mean'},
    {'Metric': 'Learner-state agreement with oracle controller', 'Value': pm(CR.state_agree)},
    {'Metric': 'Adaptation-action agreement with oracle controller', 'Value': pm(CR.action_agree)},
    {'Metric': 'Difficulty changes per minute', 'Value': pm(CR.changes_min)},
    {'Metric': 'Decision latency per step (ms, p95)', 'Value': f'{RTD.total.quantile(0.95):.0f} on {DEV_NAME} · {CPU.total.quantile(0.95):.0f} on CPU'}])
cTable.to_csv(f'{RES}/realtime_controller_summary.csv', index=False)
display(cTable.style.hide(axis='index').set_caption(f'Closed-loop learning activity · {len(CR)} unseen children · engaged clip → disengaged clip · simulated quiz answers'))

fig, ax = plt.subplots(figsize=(13, 3.2)); ax.axis('off'); ax.set_xlim(0, 13); ax.set_ylim(0, 3.2)
box(0.1, 1.9, 1.8, 0.9, 'Webcam\n(child face)', ORANGE); box(0.1, 0.4, 1.8, 0.9, 'Microphone\n(child voice)', AQUA)
box(2.3, 1.15, 1.9, 0.9, 'Ring buffer\n3 s window\nevery 1.5 s', MUTED)
box(4.6, 1.0, 2.4, 1.2, 'Engagement module\nface + voice + activity\nspeech-aware gate', BLUE, '#cde2fb')
box(7.4, 1.15, 2.1, 0.9, 'EMA + hysteresis\n+ cooldown', MUTED)
box(9.9, 1.9, 3.0, 0.9, 'Disengaged + accurate → Boredom\n→ make harder', YELLOW); box(9.9, 0.4, 3.0, 0.9, 'Disengaged + struggling → Anxiety\n→ make easier', RED)
box(9.9, 1.38, 3.0, 0.44, 'Engaged → Flow → keep level', BLUE)
for a_ in [(1.9, 2.35, 2.3, 1.8), (1.9, 0.85, 2.3, 1.4), (4.2, 1.6, 4.6, 1.6), (7.0, 1.6, 7.4, 1.6), (9.5, 1.75, 9.9, 2.3), (9.5, 1.6, 9.9, 1.6), (9.5, 1.45, 9.9, 0.85)]:
    arr(*a_)
ax.set_title('Real-time module integrated with a learning activity (closed loop)', loc='left')
show(fig, '13_realtime_integration_diagram')

fig, ax = plt.subplots(1, 2, figsize=(15.5, 4.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
for yi, (nm, d_) in enumerate([('CPU only', CPU), (DEV_NAME, RTD)]):
    left = 0.0
    for k in PARTS:
        v = d_[k].mean(); ax[0].barh(yi, v, left=left, color=P_COL[k], height=0.55, edgecolor=SURF, linewidth=2, label=P_NAME[k] if yi == 0 else None); left += v
    ax[0].text(left + BUDGET * 0.01, yi, f'{left:.0f} ms', va='center', fontsize=9, color=INK)
ax[0].axvline(BUDGET, color=RED, lw=1.4, ls='--'); ax[0].text(BUDGET, 1.42, ' 1.5 s budget (one decision per hop)', color=RED, fontsize=8.5, va='bottom')
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(['CPU only', DEV_NAME]); ax[0].set_ylim(-0.6, 1.8); ax[0].set_xlabel('Mean latency per 3 s window (ms)')
ax[0].set_xlim(0, max(BUDGET, CPU.total.mean(), RTD.total.mean()) * 1.18); ax[0].grid(axis='y', visible=False)
ax[0].legend(ncol=3, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2)); ax[0].set_title('Latency breakdown of the real-time module', loc='left')
for c in [1, 0]:
    mk = yvid == c; ax[1].scatter(po_[mk], ps_[mk], s=34, color=CLS_COL[c], edgecolor=SURF, linewidth=0.8, label=CLS_NAME[c])
ax[1].plot([0, 1], [0, 1], color=GRID, lw=1, ls='--'); ax[1].axhline(0.5, color=GRID, lw=0.8); ax[1].axvline(0.5, color=GRID, lw=0.8)
ax[1].set_xlabel('Offline video probability'); ax[1].set_ylabel('Streaming video probability'); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
ax[1].set_title(f'Streaming vs offline · r = {np.corrcoef(po_, ps_)[0, 1]:.2f}', loc='left'); ax[1].legend(loc='upper left')
show(fig, '14_realtime_latency_agreement')

ex = list(CR.sort_values('engaged_acc', ascending=False).child.iloc[[0, len(CR) // 2, -1]])
fig, ax = plt.subplots(6, 1, figsize=(13, 12), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1] * 3))
for r_, c in enumerate(ex):
    mo, orc, nE = SESS_RT[c]; a1, a2 = ax[2 * r_], ax[2 * r_ + 1]; tt = mo.time.values; tmax = tt[-1] + HOP / 2
    a1.axvspan(0, tt[nE - 1] + HOP / 2, color='#cde2fb', alpha=0.6, lw=0); a1.axvspan(tt[nE - 1] + HOP / 2, tmax, color='#fbd9cc', alpha=0.6, lw=0)
    a1.plot(tt, mo.p, color=INK2, lw=1.4, marker='o', ms=4, label='Module probability'); a1.plot(tt, mo.ema, color=INK, lw=2.2, label='Smoothed (EMA)')
    a1.axhline(0.55, color=GRID, lw=0.9, ls='--'); a1.axhline(0.45, color=GRID, lw=0.9, ls='--'); a1.set_ylim(-0.05, 1.05); a1.set_ylabel('P(engaged)')
    a1.text(0.2, 0.9, 'true: engaged', color=BLUE, fontsize=8.5); a1.text(tt[nE - 1] + HOP / 2 + 0.2, 0.9, 'true: disengaged', color=ORANGE, fontsize=8.5)
    a1.set_title(f'Child {c} · fold {fold_of.get(c, -1) + 1} (unseen) · engaged-decision accuracy {CR.set_index("child").engaged_acc[c]:.0%}', loc='left')
    a2.step(tt, orc.level, where='post', color=MUTED, lw=1.4, ls='--', label='Oracle controller (true labels)')
    a2.step(tt, mo.level, where='post', color=INK, lw=2.2, label='Module-driven controller')
    for s_ in range(3):
        mk = mo.state.values == s_; a2.scatter(tt[mk], mo.level.values[mk], s=58, color=LS_COL[s_], edgecolor=SURF, linewidth=1.2, zorder=3, label=f'{LS_NAME[s_]} → {LS_ACT[s_]}')
    a2.set_ylim(0.5, 5.5); a2.set_yticks(range(1, 6)); a2.set_ylabel('Activity level'); a2.set_xlim(0, tmax)
    if r_ == 0:
        a1.legend(loc='lower left', ncol=2, fontsize=8); a2.legend(loc='lower left', ncol=5, fontsize=7.5)
ax[-1].set_xlabel('Session time (s) · one decision every 1.5 s')
show(fig, '15_closed_loop_learning_activity')

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ax[0].hist(RTD.total, bins=30, color=BLUE, edgecolor=SURF, linewidth=1); ax[0].axvline(BUDGET, color=RED, lw=1.4, ls='--')
ax[0].set_xlabel('Total latency per window (ms)'); ax[0].set_title(f'Per-window latency · {DEV_NAME}', loc='left'); ax[0].grid(axis='x', visible=False)
ax[1].hist(CR.delay.dropna(), bins=np.arange(WIN - HOP / 2, np.nanmax([CR.delay.max(), WIN]) + HOP, HOP), color=ORANGE, edgecolor=SURF, linewidth=1.5)
ax[1].set_xlabel('Seconds from disengagement onset to decision'); ax[1].set_title('Time to detect disengagement', loc='left'); ax[1].grid(axis='x', visible=False)
sc_ = CR.sort_values('state_agree'); ax[2].bar(range(len(sc_)), sc_.state_agree, color=BLUE, width=0.72); ax[2].axhline(sc_.state_agree.mean(), color=INK2, lw=1, ls='--')
ax[2].text(len(sc_) - 0.5, sc_.state_agree.mean() + 0.02, f'mean {sc_.state_agree.mean():.2f}', ha='right', color=INK2, fontsize=9)
ax[2].set_xticks([]); ax[2].set_xlabel('Children (sorted)'); ax[2].set_ylim(0, 1.08); ax[2].set_title('Learner-state agreement with oracle', loc='left'); ax[2].grid(axis='x', visible=False)
show(fig, '16_realtime_controller_metrics')


# ---- face + voice real-time dashboard: what the module sees and decides, step by step ----
def grab_face(path, t, size=160):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000); ok, fr = cap.read(); cap.release()
    if not ok:
        return np.full((size, size, 3), 235, np.uint8)
    x0, y0, sz = detect_box([fr])
    return cv2.cvtColor(cv2.resize(fr[y0:y0 + sz, x0:x0 + sz], (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def dashboard(c, name, n_thumb=10):
    mo, orc, nE = SESS_RT[c]; tt = mo.time.values; K = len(mo); off = nE * HOP; cutb = off + 0.75
    seq = pd.concat([RTD[(RTD.child == c) & (RTD['cls'] == k)].sort_values('t') for k in ['E', 'D']], ignore_index=True)
    vids = {k: GT[(GT.child == c) & (GT.cls == k)].iloc[0].path for k in ['E', 'D']}
    wE, wD = load_audio(vids['E']), load_audio(vids['D'])
    wE = wE[:int(cutb * SR)] if len(wE) else np.zeros(int(cutb * SR), np.float32)
    wD = wD[int(0.75 * SR):] if len(wD) else np.zeros(int(max(tt[-1] - off, 1) * SR), np.float32)
    w = np.concatenate([wE, wD]).astype(np.float32); w = w / (np.abs(w).max() + 1e-8); tw = np.arange(len(w)) / SR
    tmax = max(tt[-1] + HOP / 2, tw[-1]); sel = np.unique(np.linspace(0, K - 1, n_thumb).astype(int))
    fig = plt.figure(figsize=(15.5, 12.5))
    outer = fig.add_gridspec(4, 1, height_ratios=[1.35, 0.85, 1.25, 0.95], hspace=0.38)
    top = outer[0].subgridspec(1, len(sel), wspace=0.06)
    for j, k in enumerate(sel):
        clip, tl = ('E', tt[k]) if k < nE else ('D', tt[k] - off)
        eng = bool(mo.engaged.values[k]); col = BLUE if eng else ORANGE
        a = fig.add_subplot(top[0, j]); _img_ax(a, grab_face(vids[clip], tl - WIN / 2), col)
        for sp_ in a.spines.values():
            sp_.set_linewidth(4)
        a.set_title(f'{tt[k]:.1f} s', fontsize=9.5)
        a.set_xlabel(f'P = {mo.p.values[k]:.2f}\n{"engaged" if eng else "disengaged"}', fontsize=8.5, color=col)
        if j == 0:
            _tag(a, 'a', x=-0.12)
    a_au = fig.add_subplot(outer[1]); a_p = fig.add_subplot(outer[2], sharex=a_au); a_l = fig.add_subplot(outer[3], sharex=a_au)
    for a in (a_au, a_p, a_l):
        a.axvspan(0, cutb, color='#cde2fb', alpha=0.45, lw=0); a.axvspan(cutb, tmax, color='#fbd9cc', alpha=0.45, lw=0); a.grid(False)
    db, zcr, mask = frame_feats(w)
    a_au.fill_between(np.arange(len(mask)) / 100, -1.08, 1.08, where=mask, color=AQUA, alpha=0.3, step='mid', lw=0, label='Detected speech')
    a_au.plot(tw, w, color=INK2, lw=0.35); a_au.set_ylim(-1.15, 1.15); a_au.set_yticks([-1, 0, 1]); a_au.set_ylabel('Voice')
    a_au.set_title('Child voice (16 kHz) with detected speech', loc='left'); a_au.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), fontsize=8.5); _tag(a_au, 'b', x=-0.03)
    for k in sel:
        a_p.axvline(tt[k], color=MUTED, lw=0.8, ls=':')
    a_p.plot(tt, mo.p, color=INK2, lw=1.4, marker='o', ms=4, label='Module probability')
    a_p.plot(tt, mo.ema, color=INK, lw=2.4, label='Smoothed (EMA)')
    a_p.plot(tt, seq.gate.values[:K], color=VIOLET, lw=1.8, ls='--', marker='s', ms=3.5, label='Speech-aware gate (weight on voice)')
    a_p.axhline(0.55, color=MUTED, lw=0.9, ls='--'); a_p.axhline(0.45, color=MUTED, lw=0.9, ls='--')
    a_p.text(0.2, 1.08, 'true: engaged', color=BLUE, fontsize=9); a_p.text(cutb + 0.2, 1.08, 'true: disengaged', color=ORANGE, fontsize=9)
    a_p.set_ylim(-0.05, 1.22); a_p.set_ylabel('P(engaged) / gate'); a_p.legend(loc='lower left', ncol=3, fontsize=8.5)
    a_p.set_title(f'Module output every 1.5 s · child {c} (unseen, fold {fold_of.get(c, -1) + 1})', loc='left'); _tag(a_p, 'c', x=-0.03)
    a_l.step(tt, orc.level, where='post', color=MUTED, lw=1.5, ls='--', label='Oracle controller (true labels)')
    a_l.step(tt, mo.level, where='post', color=INK, lw=2.4, label='Module-driven controller')
    for s_ in range(3):
        mk = mo.state.values == s_
        a_l.scatter(tt[mk], mo.level.values[mk], s=64, color=LS_COL[s_], edgecolor=SURF, linewidth=1.2, zorder=3, label=f'{LS_NAME[s_]} → {LS_ACT[s_].lower()}')
    a_l.set_ylim(0.5, 5.9); a_l.set_yticks(range(1, 6)); a_l.set_ylabel('Activity level'); a_l.set_xlim(0, tmax)
    a_l.legend(loc='upper left', ncol=5, fontsize=8); a_l.set_xlabel('Session time (s)'); a_l.set_title('Difficulty adaptation', loc='left'); _tag(a_l, 'd', x=-0.03)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.05)
    show(fig, name, tight=False)


dashboard(ex[0], '17_realtime_face_voice_best')
dashboard(ex[len(ex) // 2], '17_realtime_face_voice_typical')

sm = json.load(open(f'{RES}/summary.json')) if os.path.exists(f'{RES}/summary.json') else {}
sm.update(realtime_device=DEV_NAME, realtime_ms_mean=float(RTD.total.mean()), realtime_ms_p95=float(RTD.total.quantile(0.95)),
          cpu_ms_mean=float(CPU.total.mean()), cpu_ms_p95=float(CPU.total.quantile(0.95)), hop_ms=BUDGET,
          streaming_video_f1=float(scores(yvid, ps_)['F1']), streaming_offline_agreement=float(np.mean((po_ >= 0.5) == (ps_ >= 0.5))),
          controller_state_agreement=float(CR.state_agree.mean()), detect_delay_median_s=float(CR.delay.median()))
json.dump(sm, open(f'{RES}/summary.json', 'w'), indent=2)
print(f'Real time on {DEV_NAME}: {RTD.total.quantile(0.95):.0f} ms p95 per window vs {BUDGET:.0f} ms budget | CPU: {CPU.total.quantile(0.95):.0f} ms p95')
mark('realtime_stage11')

for n_ in PAPER_FIGS:
    if not os.path.exists(f'{PAPER}/{n_}.png') and os.path.exists(f'{FIGS}/{n_}.png'):
        shutil.copy(f'{FIGS}/{n_}.png', f'{PAPER}/{n_}.png')
print('paper figures in', PAPER, '->', sorted(f for f in os.listdir(PAPER) if f.endswith('.png')))
