"""Stage 1: GOLD dataset -> Drive (one time)

Part of the Colab pipeline. Stages share one Python namespace and must run in order
(see run_pipeline.py or the notebook). This file is the notebook cell verbatim."""
# %% STAGE 1 | GOLD dataset -> Drive (one time)
VID_RE = re.compile(r'St(\d+)_(PE|E|D)', re.I)


def gold_table():
    rows = []
    for p in sorted(glob.glob(f'{GOLD_DIR}/*.mp4')):
        m = VID_RE.search(os.path.basename(p))
        rows.append(dict(path=p, name=os.path.basename(p)[:-4], child=int(m.group(1)), cls=m.group(2).upper()))
    return pd.DataFrame(rows)


def import_gold(files):
    seen = {os.path.basename(p)[:-4] for p in glob.glob(f'{GOLD_DIR}/*.mp4')}
    for p in sorted(files):
        m = VID_RE.search(os.path.basename(p))
        if not m:
            continue
        name = f'St{int(m.group(1))}_{m.group(2).upper()}'
        if name not in seen:
            shutil.copy(p, f'{GOLD_DIR}/{name}.mp4'); seen.add(name)


GOLD_FOLDER_ID = '1teCAorpllKCCFRs_MdnlZZofqLx0rf0l'


def fetch_drive_folder(folder_id):
    from google.colab import auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    auth.authenticate_user()
    svc = build('drive', 'v3', cache_discovery=False)
    todo, items = [folder_id], []
    while todo:
        fid, tok = todo.pop(), None
        while True:
            r = svc.files().list(q=f"'{fid}' in parents and trashed=false", fields='nextPageToken, files(id,name,mimeType)', pageSize=1000,
                                 pageToken=tok, supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
            for f in r.get('files', []):
                if f['mimeType'] == 'application/vnd.google-apps.folder':
                    todo.append(f['id'])
                elif f['name'].lower().endswith('.mp4') and VID_RE.search(f['name']):
                    items.append(f)
            tok = r.get('nextPageToken')
            if not tok:
                break
    seen = {os.path.basename(p)[:-4] for p in glob.glob(f'{GOLD_DIR}/*.mp4')}
    for f in tqdm(sorted(items, key=lambda x: x['name']), desc='GOLD: Drive folder -> project folder'):
        m = VID_RE.search(f['name']); name = f'St{int(m.group(1))}_{m.group(2).upper()}'
        if name in seen:
            continue
        with open(f'{TMP}/dl.mp4', 'wb') as fh:
            dl = MediaIoBaseDownload(fh, svc.files().get_media(fileId=f['id'], supportsAllDrives=True), chunksize=32 * 1024 * 1024)
            fin = False
            while not fin:
                _, fin = dl.next_chunk()
        shutil.move(f'{TMP}/dl.mp4', f'{GOLD_DIR}/{name}.mp4'); seen.add(name)
    return len(seen)


if not done('gold_fetch'):
    src = []
    try:
        print('GOLD videos copied from the Drive folder:', fetch_drive_folder(GOLD_FOLDER_ID))
    except Exception as e:
        print('Drive folder fetch failed:', repr(e))
    if len(glob.glob(f'{GOLD_DIR}/*.mp4')) < 10:
        for dp, dn, fn in walk(DRIVE, 4):
            if ROOT in dp:
                continue
            hits = [os.path.join(dp, f) for f in fn if f.lower().endswith('.mp4') and VID_RE.search(f)]
            if len(hits) >= 10:
                src = hits; print('found GOLD on Drive:', dp); break
    if not src and len(glob.glob(f'{GOLD_DIR}/*.mp4')) < 10:
        from google.colab import files
        print('Select the GOLD videos (all .mp4 files or one .zip) from your computer')
        os.makedirs(f'{TMP}/up', exist_ok=True); os.chdir(f'{TMP}/up')
        for k in files.upload():
            if k.lower().endswith('.zip'):
                zipfile.ZipFile(k).extractall(f'{TMP}/up')
        os.chdir('/content')
        src = glob.glob(f'{TMP}/up/**/*.mp4', recursive=True)
    import_gold(src)
    assert len(glob.glob(f'{GOLD_DIR}/*.mp4')) > 0, 'no GOLD videos found'
    mark('gold_fetch')

GT = gold_table()
print(f'{len(GT)} videos | {GT.child.nunique()} children | classes: {GT.cls.value_counts().to_dict()}')
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1, 3]))
vc = GT.cls.value_counts().reindex(['E', 'D', 'PE']).fillna(0)
ax[0].bar(['Engaged', 'Disengaged', 'Partial'], vc.values, color=[BLUE, ORANGE, MUTED], width=0.6)
for i, v in enumerate(vc.values):
    ax[0].text(i, v + 0.5, int(v), ha='center')
ax[0].set_title('Videos per class', loc='left'); ax[0].grid(axis='x', visible=False)
pv = GT.pivot_table(index='child', columns='cls', values='name', aggfunc='count').fillna(0)
bot = np.zeros(len(pv))
for c, col, lab in [('E', BLUE, 'Engaged'), ('D', ORANGE, 'Disengaged'), ('PE', MUTED, 'Partial')]:
    if c in pv:
        ax[1].bar(pv.index, pv[c], bottom=bot, color=col, label=lab, width=0.7, edgecolor=SURF, linewidth=1.5); bot += pv[c].values
ax[1].set_title('Videos per child', loc='left'); ax[1].set_xlabel('Child ID'); ax[1].legend(ncol=3, loc='upper right'); ax[1].grid(axis='x', visible=False)
show(fig, '01_gold_inventory')
