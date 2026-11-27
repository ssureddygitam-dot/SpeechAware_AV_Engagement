"""Stage 7: MultiPENG -> features on Drive (one time, resumable per session)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 7 | MultiPENG -> features on Drive (one time, resumable per session)
quiet(False)
MP_RE = re.compile(r'^(.+)_([^_]+)_([0-4])_([0-4])_([0-4])_([0-4])\.mp4$')
if not done('mpeng_extract'):
    import kagglehub
    mp_root = kagglehub.dataset_download(MP_HANDLE)
    for dp, dn, fn in os.walk(mp_root):
        for f in fn:
            if f in ('participants.csv', 'submissions.csv'):
                shutil.copy(os.path.join(dp, f), f'{C_MP}/{f}')
    vids = {}
    for p in sorted(glob.glob(f'{mp_root}/**/*.mp4', recursive=True), key=lambda q: ('/OBS/' not in q.replace(os.sep, '/'), q)):
        m = MP_RE.match(os.path.basename(p))
        if m:
            vids.setdefault((m.group(1), m.group(2)), p)
    print('MultiPENG sessions found:', len(vids)); os.makedirs(f'{C_MP}/sessions', exist_ok=True)
    for (pid, sub), p in tqdm(vids.items(), desc='MultiPENG preprocessing'):
        out = f'{C_MP}/sessions/{pid}_{sub}.npz'
        if os.path.exists(out):
            continue
        try:
            r = process_video(p, k=MP_K)
        except Exception as e:
            print('skipped', os.path.basename(p), e); continue
        m = MP_RE.match(os.path.basename(p)); r.pop('wav')
        np.savez_compressed(f'{TMP}/m.npz', pid=pid, sub=sub, lab=np.array([int(m.group(i)) for i in range(3, 7)]), **r)
        shutil.move(f'{TMP}/m.npz', out)
    mark('mpeng_extract')

if not done('mpeng_pack'):
    fs = sorted(glob.glob(f'{C_MP}/sessions/*.npz')); X, A, S, meta = [], [], [], []
    for i, f in enumerate(tqdm(fs, desc='packing')):
        z = np.load(f); X.append(z['frames']); A.append(z['tok']); S.append(z['sp'])
        meta += [dict(sess=i, pid=str(z['pid']), sub=str(z['sub']), eng=int(z['lab'][0]), interest=int(z['lab'][1]), stress=int(z['lab'][2]), excite=int(z['lab'][3]),
                      found=bool(z['found']), has_audio=bool(z['has_audio']), dur=float(z['dur']))] * len(z['sp'])
    np.save(f'{C_MP}/X.npy', np.concatenate(X)); np.save(f'{C_MP}/A.npy', np.concatenate(A)); np.save(f'{C_MP}/S.npy', np.concatenate(S))
    pd.DataFrame(meta).to_csv(f'{C_MP}/meta.csv', index=False); del X, A, S
    mark('mpeng_pack')

mX, mA, mS = np.load(f'{C_MP}/X.npy'), np.load(f'{C_MP}/A.npy').astype(np.float32), np.load(f'{C_MP}/S.npy')
MM = pd.read_csv(f'{C_MP}/meta.csv', dtype=dict(pid=str, sub=str)); SESS = MM.drop_duplicates('sess').reset_index(drop=True)
bal = lambda x: min(range(1, 5), key=lambda t: abs((x >= t).mean() - 0.5))
ENG_THR, STR_THR = bal(SESS.eng.values), bal(SESS.stress.values)
mY = np.stack([(MM.eng.values >= ENG_THR), (MM.stress.values >= STR_THR)], 1).astype(np.int64)
STATE_NAME = ['Boredom', 'Flow', 'Anxiety']; ACTION = ['Make harder', 'Keep level', 'Make easier']; ST_COL = [YELLOW, BLUE, RED]
state_of = lambda e, s: np.where(e >= 0.5, 1, np.where(s >= 0.5, 2, 0))
mState, mPid, mSess = state_of(mY[:, 0], mY[:, 1]), MM.pid.values, MM.sess.values
print(f'sessions {len(SESS)} | players {SESS.pid.nunique()} | windows {len(MM)} | engagement high if ≥{ENG_THR} | stress high if ≥{STR_THR}')
print('states per session:', dict(zip(STATE_NAME, np.bincount(unit(mState, mSess).round().astype(int), minlength=3))), '| sessions with audio:', f'{SESS.has_audio.mean():.0%}', '| face found:', f'{SESS.found.mean():.0%}')

ex = []
for st in range(3):
    idx = np.where(mState == st)[0]; pids = list(dict.fromkeys(mPid[idx]))
    for j in sorted(set(np.linspace(0, len(pids) - 1, 3).astype(int))) if pids else []:
        ii = idx[mPid[idx] == pids[j]]; ex.append((int(ii[len(ii) // 2]), st, pids[j]))
fig = plt.figure(figsize=(15, 8.6))
outer = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.75], hspace=0.3)
top = outer[0].subgridspec(1, max(len(ex), 1), wspace=0.06)
for c, (wi, st, pid) in enumerate(ex):
    a = fig.add_subplot(top[0, c]); _img_ax(a, mX[wi, T // 2], ST_COL[st])
    for sp_ in a.spines.values():
        sp_.set_linewidth(3)
    a.set_title(f'{STATE_NAME[st]}\nplayer {pid}', fontsize=9.5)
    if c == 0:
        _tag(a, 'a', x=-0.08)
bot = outer[1].subgridspec(1, 3, width_ratios=[1.15, 0.9, 1.15], wspace=0.38)
a = fig.add_subplot(bot[0, 0]); H = pd.crosstab(SESS.stress, SESS.eng).reindex(index=range(5), columns=range(5), fill_value=0)
a.imshow(H.values, cmap=SEQ, origin='lower', aspect='auto'); a.grid(False); a.set_xticks(range(5)); a.set_yticks(range(5))
for i in range(5):
    for j in range(5):
        a.text(j, i, H.values[i, j], ha='center', va='center', fontsize=9.5, color='#ffffff' if H.values[i, j] > H.values.max() * 0.55 else INK)
ex0, sy0 = ENG_THR - 0.5, STR_THR - 0.5
for st, (x0, y0, w_, h_) in enumerate([(-0.5, -0.5, ex0 + 0.5, sy0 + 0.5), (ex0, -0.5, 4.5 - ex0, 5), (-0.5, sy0, ex0 + 0.5, 4.5 - sy0)]):
    a.add_patch(plt.Rectangle((x0 + 0.04, y0 + 0.04), w_ - 0.08, h_ - 0.08, fill=False, ec=ST_COL[st], lw=2.6, label=STATE_NAME[st]))
a.set_xlim(-0.55, 4.55); a.set_ylim(-0.55, 4.55)
a.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=8.5, handlelength=1.2, title='Learner state', title_fontsize=8.5)
a.set_xlabel(f'Self-reported engagement (high ≥ {ENG_THR})'); a.set_ylabel(f'Self-reported stress (high ≥ {STR_THR})')
a.set_title('Sessions by engagement and stress', loc='left'); _tag(a, 'b', x=-0.12)
a = fig.add_subplot(bot[0, 1]); cnt = np.bincount(unit(mState, mSess).round().astype(int), minlength=3)
a.bar(range(3), cnt, color=ST_COL, width=0.62, edgecolor=SURF, linewidth=2)
for i, v in enumerate(cnt):
    a.text(i, v + cnt.max() * 0.02, f'{v} ({v / cnt.sum():.0%})', ha='center', va='bottom', fontsize=9, color=INK)
a.set_xticks(range(3)); a.set_xticklabels([f'{STATE_NAME[i]}\n→ {ACTION[i].lower()}' for i in range(3)], fontsize=9, color=INK2)
a.set_ylim(0, cnt.max() * 1.18); a.set_ylabel('Sessions'); a.set_title('Learner state → adaptation', loc='left'); a.grid(axis='x', visible=False); _tag(a, 'c', x=-0.16)
a = fig.add_subplot(bot[0, 2]); bins = np.linspace(0, 1, 21)
for st in range(3):
    v = mS[mState == st, 0]
    if len(v) == 0:
        continue
    a.hist(v, bins=bins, density=True, color=ST_COL[st], alpha=0.12)
    a.hist(v, bins=bins, density=True, histtype='step', lw=2, color=ST_COL[st], label=f'{STATE_NAME[st]} (median {np.median(v):.2f}, silent {np.mean(v < 0.05):.0%})')
a.set_ylim(0, a.get_ylim()[1] * 1.3)
a.set_xlabel('Share of window with speech'); a.set_ylabel('Density'); a.set_title('How much players speak', loc='left'); a.legend(fontsize=8.5, loc='upper right'); a.grid(axis='x', visible=False); _tag(a, 'd', x=-0.12)
fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.08)
show(fig, '08_multipeng_overview', tight=False)
