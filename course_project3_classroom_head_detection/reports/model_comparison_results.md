# Task 5: Model Evaluation Comparison Table

Comparison on the 150 fixed classroom test images evaluated across the baseline model, self-trained fine-tuned model, and colleague's optimized model:

| Metric | Before Fine-Tuning (Baseline) | My Trained Model (User) | Colleague's Optimized Model | Delta (Colleague vs My Model) |
| :--- | :---: | :---: | :---: | :---: |
| **Precision @ conf 0.25** | 0.7891 (78.9%) | 0.7800 (78.0%) | **0.7929 (79.3%)** | **+1.29%** |
| **Recall @ conf 0.25** | 0.2447 (24.5%) | 0.8696 (87.0%) | **0.8760 (87.6%)** | **+0.64%** |
| **AP50 (IoU = 0.50)** | 0.4517 (45.2%) | 0.8813 (88.1%) | **0.8900 (89.0%)** | **+0.87%** |
| **AP50 to 95 (COCO)** | 0.1366 (13.7%) | 0.3772 (37.7%) | **0.3847 (38.5%)** | **+0.75%** |
| **Latency per Image (MPS)** | 160.05 ms (6.2 FPS) | 47.33 ms (21.1 FPS) | **34.84 ms (28.7 FPS)** | **-12.49 ms (26% faster)** |

### Analysis & Observations
- **My Trained Model (`final_classroom_model.pt`)**: Strong baseline fine-tuning that resolves the heavy false-negative problem of the general detector, jumping from 24.5% to 87.0% recall and 45.2% to 88.1% AP50.
- **Colleague's Optimized Model (`optimized_classroom_model.pt`)**: Further pushes detection accuracy to 89.0% AP50 and 87.6% recall while achieving significantly faster inference throughput (34.84 ms per image, 28.7 FPS on Apple Silicon MPS).
