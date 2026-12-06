#!/usr/bin/env bash
# ==============================================================================
# train_wsl.sh: Optimized Model Training Runner for WSL / Linux (CUDA / GPU)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "=========================================================="
echo " Starting LSTM Asset Allocation Model Training on WSL     "
echo "=========================================================="

# Check Python environment
PYTHON_BIN="$(which python3 || which python)"
echo "Using Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA Available: {torch.cuda.is_available()} | Device Count: {torch.cuda.device_count()}')"

# Create required directories
mkdir -p artifacts/figures artifacts/eda

# Run training with auto GPU detection and ablation study
echo ""
echo ">> Step 1/2: Training Multi-Asset LSTM & Running Ablations..."
"${PYTHON_BIN}" -m src.train --device auto --epochs 50

# Run delayed-execution backtest and diagnostic plotting
echo ""
echo ">> Step 2/2: Running Delayed-Execution Local Backtest..."
"${PYTHON_BIN}" -m src.backtest

echo ""
echo "=========================================================="
echo " Training & Local Backtesting Complete!                   "
echo " Frozen model saved to: artifacts/final_lstm.pt           "
echo " Diagnostic figures in: artifacts/figures/                "
echo "=========================================================="
