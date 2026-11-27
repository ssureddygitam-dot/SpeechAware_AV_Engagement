"""Stage 3: GOLD windows: face frames + 16 kHz voice + speech activity + WavLM tokens

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 3 | GOLD windows: face frames + 16 kHz voice + speech activity + WavLM tokens
if not done('gold_prep'):
    for r in tqdm(GT.itertuples(), total=len(GT), desc='GOLD preprocessing'):
        out = f'{C_GOLD}/{r.name}.npz'
        if os.path.exists(out):
            continue
        np.savez_compressed(f'{TMP}/g.npz', **process_video(r.path))
        shutil.move(f'{TMP}/g.npz', out)
    mark('gold_prep')

G = dict(X=[], A=[], S=[], W=[], y=[], child=[], vid=[], dur=[], found=[])
for vi, r in enumerate(GT.itertuples()):
    z = np.load(f'{C_GOLD}/{r.name}.npz'); n = len(z['sp'])
    G['X'].append(z['frames']); G['A'].append(z['tok']); G['S'].append(z['sp']); G['W'].append(z['wav'])
    G['y'] += [{'E': 1, 'D': 0, 'PE': -1}[r.cls]] * n; G['child'] += [r.child] * n; G['vid'] += [vi] * n
    G['dur'].append(float(z['dur'])); G['found'].append(bool(z['found']))
for k in ['X', 'A', 'S', 'W']:
    G[k] = np.concatenate(G[k])
for k in ['y', 'child', 'vid']:
    G[k] = np.array(G[k])
print(f'windows: {len(G["y"])} | engaged {int((G["y"] == 1).sum())} | disengaged {int((G["y"] == 0).sum())} | partial (held out) {int((G["y"] == -1).sum())} | face found in {np.mean(G["found"]):.0%} of videos')

def _stretch(im):
    im = im.astype(np.float32); lo = im.min((0, 1), keepdims=True); hi = im.max((0, 1), keepdims=True)
    return (im - lo) / (hi - lo + 1e-6)


def _tag(a, s, x=-0.02):
    a.text(x, 1.02, s, transform=a.transAxes, fontsize=13, fontweight='bold', ha='right', va='bottom', color=INK)


def _img_ax(a, im, col=None):
    a.imshow(im); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for sp_ in a.spines.values():
        sp_.set_visible(True); sp_.set_color(col or GRID); sp_.set_linewidth(2 if col else 0.8)


lab = G['y'] >= 0
both = [c for c in dict.fromkeys(G['child'][lab]) if (G['child'][G['y'] == 1] == c).any() and (G['child'][G['y'] == 0] == c).any()]
kids = [both[int(j)] for j in np.linspace(0, len(both) - 1, 3)]


def _mid(child, cls):
    ii = np.where((G['child'] == child) & (G['y'] == cls))[0]
    return int(ii[len(ii) // 2])


pick = [(_mid(ch, cls), cls, ch) for ch in kids for cls in (1, 0)]
fig = plt.figure(figsize=(13.5, 12))
outer = fig.add_gridspec(3, 1, height_ratios=[3.1, 1.0, 1.55], hspace=0.16)
top = outer[0].subgridspec(3, 6, wspace=0.06, hspace=0.06)
SPACES = [('RGB', None), ('HSV', cv2.COLOR_RGB2HSV), ('LUV', cv2.COLOR_RGB2LUV)]
for c, (wi, cls, ch) in enumerate(pick):
    im = G['X'][wi, T // 2]
    for rrow, (nm, conv) in enumerate(SPACES):
        a = fig.add_subplot(top[rrow, c])
        _img_ax(a, im if conv is None else _stretch(cv2.cvtColor(im, conv)), CLS_COL[cls])
        if rrow == 0:
            a.set_title(f'{CLS_NAME[cls]}\nchild {ch}', fontsize=9.5, color=CLS_COL[cls], fontweight='bold')
        if c == 0:
            a.set_ylabel(nm, fontsize=10.5, fontweight='bold', color=INK2, rotation=0, ha='right', va='center', labelpad=10)
        if rrow == 0 and c == 0:
            _tag(a, 'a', x=-0.32)
strip = outer[1].subgridspec(1, T, wspace=0.04)
ws = pick[0][0]
for f in range(T):
    a = fig.add_subplot(strip[0, f]); _img_ax(a, G['X'][ws, f]); a.set_xlabel(f'frame {f + 1}', fontsize=8.5, color=MUTED)
    if f == 0:
        _tag(a, 'b', x=-0.1)
        a.set_title(f'One {WIN:.0f} s window = {T} face frames (child {pick[0][2]}, engaged)', loc='left', fontsize=10.5)
bot = outer[2].subgridspec(1, 3, wspace=0.3)
vcls = np.array([{'E': 1, 'D': 0, 'PE': -1}[c] for c in GT.cls]); dur = np.array(G['dur'])
a = fig.add_subplot(bot[0, 0]); bins = np.linspace(dur.min(), dur.max(), 12)
for c in [1, 0]:
    a.hist(dur[vcls == c], bins=bins, color=CLS_COL[c], alpha=0.25); a.hist(dur[vcls == c], bins=bins, color=CLS_COL[c], histtype='step', lw=2, label=f'{CLS_NAME[c]} (n = {(vcls == c).sum()})')
a.axvline(np.median(dur), color=INK2, lw=1, ls='--', label=f'Median {np.median(dur):.1f} s'); a.set_ylim(0, a.get_ylim()[1] * 1.35)
a.set_title('Video length', loc='left'); a.set_xlabel('Duration (s)'); a.set_ylabel('Videos'); a.legend(fontsize=8.5, loc='upper left', ncol=1); a.grid(axis='x', visible=False); _tag(a, 'c')
a = fig.add_subplot(bot[0, 1]); bins = np.linspace(0, 1, 21)
for c in [1, 0]:
    v = G['S'][G['y'] == c, 0]
    a.hist(v, bins=bins, density=True, color=CLS_COL[c], alpha=0.22); a.hist(v, bins=bins, density=True, color=CLS_COL[c], histtype='step', lw=2, label=f'{CLS_NAME[c]} (median {np.median(v):.2f})')
a.set_ylim(0, a.get_ylim()[1] * 1.3)
a.set_title('Speech in each 3 s window', loc='left'); a.set_xlabel('Share of window with speech'); a.set_ylabel('Density'); a.legend(fontsize=8.5, loc='upper left'); a.grid(axis='x', visible=False); _tag(a, 'd')
a = fig.add_subplot(bot[0, 2])
cand = np.where(lab)[0]; wi = int(cand[np.argmin(np.abs(G['S'][cand, 0] - 0.5))])
w = G['W'][wi].astype(np.float32); w = w / (np.abs(w).max() + 1e-8); tt = np.arange(len(w)) / SR
db, zcr, mask = frame_feats(w)
a.fill_between(np.arange(len(mask)) / 100, -1.05, 1.05, where=mask, color=BLUE, alpha=0.15, step='mid', lw=0, label='Detected speech')
a.plot(tt, w, color=INK2, lw=0.45)
a.set_xlim(0, WIN); a.set_ylim(-1.1, 1.55); a.set_yticks([-1, 0, 1])
a.set_title(f'Voice and speech activity (child {G["child"][wi]}, {CLS_NAME[int(G["y"][wi])].lower()})', loc='left', fontsize=10.5)
a.set_xlabel('Time (s)'); a.set_ylabel('Amplitude (normalised)'); a.legend(loc='upper right', fontsize=8.5); a.grid(False); _tag(a, 'e')
fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.05)
show(fig, '02_gold_windows', tight=False)
