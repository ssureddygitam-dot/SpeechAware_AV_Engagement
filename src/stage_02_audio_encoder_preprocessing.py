"""Stage 2: Audio encoder (WavLM; WavLM-RAG weights when available) + preprocessing tools

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 2 | Audio encoder (WavLM; WavLM-RAG weights when available) + preprocessing tools
from transformers import WavLMModel, AutoFeatureExtractor
FE = AutoFeatureExtractor.from_pretrained('microsoft/wavlm-base-plus')
WAVLM = WavLMModel.from_pretrained('microsoft/wavlm-base-plus')
USE_RAG = False   # False = reported results (generic WavLM voice); True = WavLM-RAG voice ablation
RAG_CKPT = ''


def find_rag():
    if RAG_CKPT and os.path.exists(RAG_CKPT):
        return RAG_CKPT
    c = sorted(glob.glob(f'{RAG_DIR}/checkpoints/*NoSupCon*seed42*_best.pt')) + sorted(glob.glob(f'{RAG_DIR}/**/*seed42*best*.pt', recursive=True))
    if not c:
        c = [os.path.join(dp, f) for dp, dn, fn in walk(DRIVE, 5) for f in fn if re.search(r'(?i)wavlm.?rag.*seed42.*best.*\.pt$', f)]
    return c[0] if c else None


RAG_PATH = find_rag() if USE_RAG else None; RAG_LOADED = 0
print('WavLM-RAG checkpoint:', RAG_PATH if USE_RAG and RAG_PATH else ("off (USE_RAG = False) -> generic WavLM voice" if not USE_RAG else "NOT FOUND -> copy WavLMRAG_Final_NoSupCon_seed42_best.pt to Drive or set RAG_CKPT"))
WAVLM = WAVLM.to(dev).eval()
for p in WAVLM.parameters():
    p.requires_grad = False
HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def load_audio(path):
    out = f'{TMP}/a.wav'
    if os.path.exists(out):
        os.remove(out)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(SR), out], check=False)
    if not os.path.exists(out):
        return np.zeros(0, np.float32)
    return sf.read(out, dtype='float32')[0]


def frame_feats(w):
    if len(w) < 400:
        w = np.pad(w, (0, 400 - len(w)))
    fr = np.lib.stride_tricks.sliding_window_view(w, 400)[::160]
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1) + 1e-12) + 1e-8)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(1)
    mask = (db > np.percentile(db, 10) + 10) & (db > -55)
    return db, zcr, mask


def win_sp(db, zcr, mask, t0, t1):
    a = int(t0 * 100); b = max(int(t1 * 100), a + 1); m = mask[a:b]
    if len(m) == 0:
        return np.zeros(DS, np.float32)
    seg = int((np.diff(m.astype(int)) == 1).sum() + m[0])
    return np.array([m.mean(), np.clip((db[a:b].mean() + 60) / 60, 0, 1), zcr[a:b].mean(), min(seg, 10) / 10], np.float32)


def cut(w, t0):
    a = int(t0 * SR); seg = w[a:a + int(WIN * SR)]
    return np.pad(seg, (0, int(WIN * SR) - len(seg))).astype(np.float32)


@torch.no_grad()
def wav_tokens(wavs):
    out = []
    for i in range(0, len(wavs), 16):
        x = torch.tensor(np.asarray(wavs[i:i + 16], dtype=np.float32))
        if getattr(FE, 'do_normalize', False):
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        with torch.autocast(device_type=dev.type, enabled=dev.type == 'cuda'):
            h = WAVLM(x.to(dev), output_hidden_states=True).hidden_states
        h = torch.stack(h[-4:]).mean(0).float()
        out.append(F.adaptive_avg_pool1d(h.transpose(1, 2), T).transpose(1, 2).cpu())
    return torch.cat(out).numpy().astype(np.float16)


def face_box(path, n=6):
    cap = cv2.VideoCapture(path)
    N, W, H = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    boxes = []
    for i in np.linspace(0, max(N - 2, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); sc = 960 / max(g.shape); g = cv2.resize(g, None, fx=sc, fy=sc)
        d = HAAR.detectMultiScale(g, 1.1, 5, minSize=(48, 48))
        if len(d):
            x, y, w, h = max(d, key=lambda b: b[2] * b[3]); boxes.append([x / sc, y / sc, w / sc, h / sc])
    cap.release()
    if boxes:
        x, y, w, h = np.median(boxes, 0); cx, cy, s = x + w / 2, y + h / 2, max(w, h) * 1.3
    else:
        cx, cy, s = W / 2, H / 2, min(W, H) * 0.7
    s = int(max(8, min(s, W, H)))
    x0 = int(max(0, min(cx - s / 2, W - s))); y0 = int(max(0, min(cy - s / 2, H - s)))
    return (x0, y0, s), bool(boxes), N, fps


def grab(path, idxs, box):
    x0, y0, s = box; cap = cv2.VideoCapture(path); got = {}
    want = sorted(set(int(i) for i in idxs))
    if len(want) > 1 and want[-1] - want[0] <= 40 * len(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, want[0]); cur = want[0]; ws = set(want)
        while cur <= want[-1]:
            ok, fr = cap.read()
            if not ok:
                break
            if cur in ws:
                got[cur] = fr
            cur += 1
    else:
        for i in want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
            if ok:
                got[i] = fr
    cap.release()
    res, last = [], np.zeros((IMG, IMG, 3), np.uint8)
    for i in idxs:
        fr = got.get(int(i))
        if fr is not None:
            last = cv2.cvtColor(cv2.resize(fr[y0:y0 + s, x0:x0 + s], (IMG, IMG), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        res.append(last)
    return np.stack(res)


def process_video(path, starts=None, k=None):
    box, found, N, fps = face_box(path)
    dur = N / fps
    if starts is None:
        if k is None:
            starts = np.arange(0, max(dur - WIN, 0) + 1e-6, HOP)
        else:
            starts = np.clip((np.arange(k) + 0.5) / k * dur - WIN / 2, 0, max(dur - WIN, 0))
    idx = np.concatenate([np.clip(((t0 + (np.arange(T) + 0.5) / T * WIN) * fps).astype(int), 0, max(N - 1, 0)) for t0 in starts])
    frames = grab(path, idx, box).reshape(len(starts), T, IMG, IMG, 3)
    w = load_audio(path)
    has_audio = len(w) > 0
    if not has_audio:
        w = np.zeros(int(dur * SR) + SR, np.float32)
    db, zcr, mask = frame_feats(w)
    wavs = np.stack([cut(w, t0) for t0 in starts])
    sp = np.stack([win_sp(db, zcr, mask, t0, t0 + WIN) for t0 in starts])
    if not has_audio:
        sp[:] = 0
    return dict(frames=frames, wav=wavs.astype(np.float16), sp=sp, tok=wav_tokens(wavs), found=found, has_audio=has_audio, dur=dur, starts=np.asarray(starts, np.float32))
