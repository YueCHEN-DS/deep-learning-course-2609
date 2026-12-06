# Deep Learning Course 2609

Repository for coursework, deep learning models, and interactive web applications for **Deep Learning Course 2609**.

---

## Course Projects

### [📁 Project 1: Handwritten Digit Recognition (`course_project1_handwritting_recognition`)](./course_project1_handwritting_recognition/)
A complete machine learning project comparing three distinct model architectures on the MNIST dataset:
- **Classical Linear ML**: Scikit-Learn Multinomial Logistic Regression (**92.59%** accuracy)
- **Deep Feed-Forward Network**: PyTorch Multi-Layer Perceptron (MLP) (**97.68%** accuracy)
- **Spatial Deep Learning**: PyTorch 2-Stage Convolutional Neural Network (CNN) (**99.11%** accuracy)
- **Web Application**: Client-side interactive canvas with real-time multi-model inference and 3-way live comparison on port **8791**.

Documentation:
- [Project 1 README](./course_project1_handwritting_recognition/README.md)
- [Presentation Guide & Defense Prep](./course_project1_handwritting_recognition/PRESENTATION_GUIDE.md)

---

### [📁 Project 2: Hotel Review Aspect-Based Sentiment Analysis (`course_project2_hotel_review_sentiment_analysis`)](./course_project2_hotel_review_sentiment_analysis/)
A fine-grained, multi-task NLP sentiment analysis system classifying Chinese hotel reviews across **8 aspects × 5 sentiment states** (40-output logits):
- **Core Architecture**: Deep PyTorch MLP (`256 → 384 → 192 → 40`) trained on 256-dimensional Qwen text embeddings.
- **4-Generation Evolution Benchmark**:
  - **Gen 1** (100 baseline records): `50.00%` Acc / `0.416` Mention-F1 / `0.284` Macro-F1
  - **Gen 2** (500 records): `76.35%` Acc / `0.626` Mention-F1 / `0.394` Macro-F1
  - **Gen 3** (1,000 records): `85.31%` Acc / `0.714` Mention-F1 / `0.497` Macro-F1
  - **Gen 4 Champion** (2,000 full audited records): **`87.64%` Acc / `0.790` Mention-F1 / `0.554` Macro-F1** (with 0.399 Test Loss)
- **FastAPI & Glassmorphism Web Studio** (Running on port **8792**):
  - **Review Sentiment Analyzer**: Multi-sentence review decomposition with $[-100, +100]$ score aggregation: $S_a = 100 \times \frac{\sum s_{ia}}{n_a}$.
  - **Single Sentence Inspector**: Live aspect detection probe with probability breakdown.
  - **Benchmark Evolution Dashboard**: Detailed Gen 1 ~ Gen 4 metric progression tables, per-aspect F1 charts, and training loss curves.
  - **Training Dataset Studio**: 2,000-sample visualizer, model disagreement filter, in-browser ground truth editor, and 1-click hot retraining workflow.

Documentation:
- [Project 2 README](./course_project2_hotel_review_sentiment_analysis/README.md)
- [Presentation Guide & Defense Prep](./course_project2_hotel_review_sentiment_analysis/PRESENTATION_GUIDE.md)
- [Annotation Notes & Multi-Agent Audit](./course_project2_hotel_review_sentiment_analysis/labels_final_2000_v4_mlp_notes.md)
- [MLP Optimization & Ablation Report](./course_project2_hotel_review_sentiment_analysis/experiments/mlp_optimization_analysis.md)

---

### [📁 Project 3: Classroom Head Detection (`course_project3_classroom_head_detection`)](./course_project3_classroom_head_detection/)
An end-to-end **object detection** project on a 1,300-image classroom dataset — annotate, audit, evaluate, fine-tune, compare:
- **Starting detector** (YOLOv8n, 3.01M params): Precision **78.91%** but Recall only **24.47%** — the general-scene checkpoint almost ignores back-row heads.
- **Classroom fine-tuned champion**: Recall **86.96%**, AP50 **88.13%**, AP50:95 **37.72%**, latency **47 ms/image** on Apple M4 (MPS).
- **Annotation & inspection studio**: Flask + canvas app with zoom/pan, 8 resize handles, non-destructive label saving and YOLO export on port **5055**.
- **Quality work**: automated integrity check over 38,031 boxes plus a 50-image hand audit (crowded / moderate / quiet / general scenes) with per-image evidence.

Documentation:
- [Project 3 README](./course_project3_classroom_head_detection/README.md)
- [Presentation Guide & Defense Prep](./course_project3_classroom_head_detection/PRESENTATION_GUIDE.md)
- [Model Comparison Table (Task 5)](./course_project3_classroom_head_detection/reports/model_comparison_results.md)
- [Annotation Inspection Log (Task 2)](./course_project3_classroom_head_detection/reports/annotation_inspection_log.md)

---

### [📁 Project 4: LSTM Dynamic Multi-Asset Allocation (`course_project4_lstm_asset_allocation`)](./course_project4_lstm_asset_allocation/)
An LSTM return-forecasting pipeline turned into a live portfolio-allocation API across 7 U.S. ETFs + CASH:
- **Features & model**: 88 causal technical/macro features, 21-day purged chronological splits, PyTorch `MultiAssetLSTM`.
- **Allocation**: regime- and shock-aware rule engine producing non-negative weights that sum to 1.
- **Public replay 2021–2023** ($10,000 start): LSTM strategy **$33,169.77 / +231.70%**, CAGR **49.45%**, annualized vol **13.26%**, max drawdown **−7.12%** — versus QQQ buy & hold at **+33.84%** with a **−35.12%** drawdown.
- **Serving**: FastAPI `POST /predict` on a 252-row window, plus `POST /predict-alternative` (non-neural dual momentum) and a frozen PPO RL endpoint.
- **Extra stages**: 8-model specialist ensemble (Stage 7), expanding walk-forward engine (Stage 8), and delayed-execution backtesting on port **8744 / 8745**.

Documentation:
- [Project 4 README](./course_project4_lstm_asset_allocation/README.md)
- [Presentation Guide & Defense Prep](./course_project4_lstm_asset_allocation/PRESENTATION_GUIDE.md)
- [API Contract & Timing Rules](./course_project4_lstm_asset_allocation/API_CONTRACT.md)
- [RL Backend Architecture](./course_project4_lstm_asset_allocation/RL_BACKEND.md)
