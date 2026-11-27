# Speech-Aware Gated Audio-Visual Fusion for Real-Time Engagement Recognition and Adaptive Difficulty in Children's Learning Activities

Code for a real-time audio-visual engagement module for children. The module combines face video, the child's voice, and speech and motion activity through a speech-aware gate. A difficulty controller then uses its output to adapt a learning activity.

- **GOLD (37 children):** binary engagement recognition on unseen children.
- **MultiPENG (39 players):** learner state (Boredom / Flow / Anxiety) and adaptation direction (make harder / keep level / make easier) on unseen players.
- **Real time:** causal streaming replay with a decision every 1.5 s, plus a simulated closed-loop learning activity.

## Headline results (unseen participants, 3 seeds)

| | Video F1 | Video AUC |
|---|---|---|
| Proposed (GOLD) | **0.928 ± 0.017** | **0.978 ± 0.003** |
| VideoMAE-B | 0.928 ± 0.017 | 0.961 ± 0.003 |
| VideoMAE + HuBERT (early fusion) | 0.928 ± 0.006 | 0.956 ± 0.017 |
| ViT-B/16 + transformer | 0.765 ± 0.027 | 0.811 ± 0.005 |
| ResNet-50 + BiLSTM | 0.708 ± 0.015 | 0.779 ± 0.005 |

- **MultiPENG:** learner-state macro-F1 is 0.555 for the proposed model and 0.521 for flow theory (McNemar p < 0.001).
- **Latency:** 171.8 ms mean and 275.6 ms p95 per decision on a Tesla T4, against a 1,500 ms budget.
- **Closed loop:** disengagement detected in 92% of children, with a 3.0 s median delay.
- **Full results:** `results/reported_results.json`.

**Statistics:** the AUC gain over VideoMAE-B is not significant (DeLong p = 0.124). The gate's own contribution is also not significant. After Holm correction, the proposed model is significantly better than CNN-LSTM, ViT, wav2vec 2.0, HuBERT, video-only, late fusion and concatenation fusion.

**Closed loop:** the closed-loop study replays recorded children's audio-visual streams with simulated quiz answers. It is not a live study with children.

## Package layout

```
SpeechAware_AV_Engagement/
├── README.md
├── requirements.txt
├── CITATION.cff
├── .gitignore
├── run_pipeline.py                 # runs all stages in order in one namespace
├── config/
│   ├── config.json                 # every setting used (paths, windowing, models, training, controller, statistics)
│   ├── config.yaml                 # same content as YAML
│   └── stages.json                 # stage list -> script file
├── notebooks/
│   └── SpeechAware_AudioVisual_FINAL.ipynb   # the full pipeline, outputs cleared
├── src/                            # one file per notebook stage (verbatim cell code)
│   ├── stage_00_setup.py
│   ├── ...
│   └── stage_11_realtime_closed_loop.py
├── results/
│   └── reported_results.json       # all reported numbers
└── docs/
    └── figures.md                  # what each saved figure shows
```

## Requirements

- Google Colab with a GPU runtime (tested on an NVIDIA Tesla T4, 16 GB).
- Google Drive with about 20 GB free for data, caches, checkpoints and results.
- A Kaggle account for MultiPENG (`kagglehub` asks for credentials the first time).

Stage 0 installs the packages Colab is missing. To pin versions for a paper, run `pip freeze > requirements-lock.txt` after Stage 0 and commit the file.

## Data

Neither dataset is redistributed here. Each is downloaded from its source and its licence applies.

| Dataset | How it is obtained | Where it goes |
|---|---|---|
| GOLD | Stage 1 copies the authors' public Google Drive folder (folder id in `src/stage_01_gold_download.py`). If that fails, place `St<child>_<E\|D\|PE>.mp4` files in the GOLD folder. | `MyDrive/Obj3_SpeechAware_AV/data/GOLD` |
| MultiPENG | Stage 7 downloads `ammarrashed23/multimodal-player-engagement` with `kagglehub` (13.2 GB). | Features cached in `cache/mpeng` |

GOLD contains children's faces and voices. Do not publish raw frames or outputs of identifiable children without the consent the dataset terms require. The notebook in this package has its outputs cleared for that reason.

## How to run

**Notebook (recommended)**
1. Upload `notebooks/SpeechAware_AudioVisual_FINAL.ipynb` to Colab and choose a GPU runtime.
2. Run all cells from top to bottom. Stage 0 mounts Drive. If Stage 0 repairs OpenCV it restarts the runtime; run it again.
3. Every stage writes a done-marker in `state/` and caches its outputs on Drive, so a rerun resumes where it stopped and skips finished training.

**Scripts**
```bash
git clone <this repository> && cd SpeechAware_AV_Engagement
python run_pipeline.py --list        # show the stages
python run_pipeline.py               # run everything (inside Colab, after Drive is mounted by Stage 0)
python run_pipeline.py --until 6G    # stop after a stage
```
The stage files share one namespace and must run in order. `run_pipeline.py` handles that.

### Optional: WavLM-RAG voice encoder
`USE_RAG = False` in Stage 2 gives the reported results with the public WavLM base-plus. Setting `USE_RAG = True` loads a WavLM-RAG checkpoint (`*NoSupCon*seed42*_best.pt`) and saves its results under separate names (`gold_v5_rag`, `gold_v6_vmae_rag`). It did not improve results and is not part of the reported model.

## Pipeline stages

| Stage | File | What it does |
|---|---|---|
| 0 | `stage_00_setup.py` | Packages, Drive, paths, constants, plotting style |
| 1 | `stage_01_gold_download.py` | Copies GOLD videos to Drive; dataset inventory |
| 2 | `stage_02_audio_encoder_preprocessing.py` | WavLM encoder, face detection, audio and speech-activity tools |
| 3 | `stage_03_gold_windows.py` | 3 s windows: 8 face frames, 16 kHz voice, speech activity, WavLM tokens |
| 4 | `stage_04_face_encoder_tricolour.py` | Tri-colour (RGB/HSV/LUV) face transformer, trained per fold |
| 5 | `stage_05_fusion_model.py` | Speech-aware audio-visual fusion model and cross-validation runner |
| 6–6E | `stage_06*` | GOLD development experiments (calibration, motion, cross-fitting, WavLM-RAG) |
| 6F | `stage_06f_gold_published_baselines.py` | Six published architectures on the same folds and seeds |
| 6G | `stage_06g_gold_final_videomae.py` | Final GOLD model (+ VideoMAE stream), DeLong and McNemar tests, final tables |
| 7 | `stage_07_multipeng_features.py` | MultiPENG download and feature extraction |
| 8–9B | `stage_08*`, `stage_09*` | MultiPENG transfer and development experiments |
| 9C | `stage_09c_multipeng_final.py` | Final MultiPENG model (reliability gates + nested fallback), bootstrap CIs |
| 10 | `stage_10_final_summary.py` | Summary tables and `summary.json` |
| 11 | `stage_11_realtime_closed_loop.py` | Streaming replay, latency (GPU and CPU), closed-loop controller, dashboards |

## Outputs (on Drive, under `Obj3_SpeechAware_AV/`)

| Folder | Content |
|---|---|
| `results/` | CSV tables (`gold_final_results.csv`, `gold_published_baselines.csv`, `multipeng_final_results.csv`, `realtime_latency.csv`, `realtime_vs_offline.csv`, `realtime_controller_*.csv`) and `summary.json` |
| `results/<tag>/` | Per-fold, per-seed fusion checkpoints and out-of-fold predictions |
| `ckpt/` | Face-encoder checkpoints per fold |
| `figures/` | Every figure, 300 dpi PNG |
| `figures_paper/` | The paper figures only, PNG (300 dpi) and PDF |

## Reproducibility

- **Seeds:** 42, 52, 62 for Python, NumPy and PyTorch. cuDNN is not forced to be deterministic, so reruns can differ in the third decimal.
- **GOLD:** leave-children-out, 5 folds (children shuffled with seed 7). Validation uses 20% of the training children. The face evidence is cross-fitted with 4 inner folds, so the fusion layer never trains on face outputs for a child the face encoder saw.
- **MultiPENG:** StratifiedGroupKFold by player, 7 folds, seed 7.
- **Statistics:** DeLong test for paired AUCs, exact McNemar test, Holm correction over the 15 GOLD comparisons, and 2,000 bootstrap resamples (seed 0) for the MultiPENG confidence intervals.
- **Run time on a T4:** 45 GOLD fusion runs take about 50 s; 90 baseline head runs about 49 s; streaming replay takes 172 ms per window.
- **Settings:** every hyperparameter is listed in `config/config.json`.

## Citation

See `CITATION.cff`. Fill in the authors and venue before release.

## Licence

No licence file is included yet. Choose one, for example MIT or Apache-2.0, and add it as `LICENSE`. The datasets keep their own licences.
