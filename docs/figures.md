# Figures

The notebook saves every figure to `figures/` (300 dpi PNG). The paper figures below are also saved to `figures_paper/` as PNG and PDF.

| File | Stage | Shows |
|---|---|---|
| `02_gold_windows` | 3 | GOLD faces in RGB/HSV/LUV, the 8 frames of one window, video length, speech share, voice example |
| `07g_gold_published_vs_proposed` | 6G | Video F1 and AUC of the published architectures vs the proposed model, and ROC curves |
| `07h_gold_final_ablation_gate` | 6G | Ablation (video F1) and the speech-aware gate against the share of speech |
| `08_multipeng_overview` | 7 | Players by state, engagement × stress grid, state counts, speech share |
| `09c_multipeng_final_model_comparison` | 9C | Engagement, stress, learner-state F1 and adaptation direction on MultiPENG |
| `10c_multipeng_final_adaptation` | 9C | Confusion matrices and correct-adaptation rate |
| `10d_multipeng_face_predictions` | 9C | Player faces with predicted vs true learner state |
| `12_final_summary` | 10 | GOLD and MultiPENG summary |
| `13_realtime_integration_diagram` | 11 | Real-time module integrated with a learning activity |
| `14_realtime_latency_agreement` | 11 | Latency breakdown (GPU, CPU) and streaming vs offline agreement |
| `15_closed_loop_learning_activity` | 11 | Closed loop for three children: probability and difficulty level |
| `16_realtime_controller_metrics` | 11 | Latency distribution, time to detect, agreement with the oracle |
| `17_realtime_face_voice_best` / `_typical` | 11 | Face strip, voice, module output, gate and difficulty for one child |

Figures with GOLD faces show identifiable children. Check the dataset terms before publishing them.
