# Specialist Ensemble RL Backend

## 1. Hybrid RL Architecture (`POST /predict-rl`)

The primary `POST /predict` route in `starter/server_template.py` serves the frozen Stage 7 8-Model Specialist Ensemble. The separate `POST /predict-rl` route serves the frozen 63-input hybrid checkpoint `rl-hybrid-20261022-d412c28671f6`. It combines 35 out-of-fold specialist signals and 20 causal market features (55 features total in `src/rl/improvement.py`) with the 8-dimensional Stage 7 anchor allocation, learning a bounded residual (`component_delta = 0.10`) around the `renormalize_noncash_v1` anchor transformation while capping `CASH` at 10%.

Both prediction endpoints enforce the 252-row chronological request contract and return only the eight-key `weights` object in the response body. `IRX` keys remain required (`null` observations use causal missing-value handling). Hybrid RL responses identify the checkpoint through `X-RL-Model-Version`, `X-RL-Experimental: true`, and `X-RL-Quality-Qualified: false`.

`GET /predict-rl/status` reports sanitized readiness, version, model kind, experimental/qualification flags, the 10% `CASH` cap, and numeric metrics. When `QUANT_RL_RESEARCH_BUNDLE` is unset or invalid, `POST /predict-rl` returns HTTP 503 and never substitutes Stage 7.

### Key Hybrid RL Modules
- `src/rl/serving.py`: Fail-closed manifest and SHA-256 verifier for the hybrid bundle and Stage 7 anchor files.
- `src/rl/improvement.py`: 55-feature causal state construction, zero-cash anchor transformations, and bounded residual projection.
- `src/rl/improvement_inference.py`: Stateless 252-row inference composition combining `ImprovedSpecialistSignals`, `ImprovedActor`, and the Stage 7 anchor provider.
- `src/rl/improvement_signals.py`: Out-of-fold specialist signal generator and bundle loader.
- `src/rl/improvement_train.py` & `src/rl/improvement_continue.py`: Squashed-Gaussian PPO training loop and continuation run planner.
- `src/rl/cash_sleeve.py` & `src/rl/residual_activation.py`: Cash-to-SHY anchor utilities and training-quantile VIX activation gates.

---

## 2. Standalone V1 PPO Release (`starter.rl_server:app`)

The V1 PPO workflow trains out-of-fold specialist copies and a stateless 35-input PPO actor (`net_arch = [32, 32]`, `tanh` activation) on the 2005–2023 dataset:
- `src/rl/signals.py`: Fits and loads the 35-dimensional `SpecialistSignals` bundle (7 neural specialists, 7 tabular specialists, and the crash gatekeeper).
- `src/rl/environment.py`: Simulates the 21-trading-day holding period with $t \to t+1$ execution delay and daily drift.
- `src/rl/common.py`: Portable PyTorch actor network and observation normalizer.
- `src/rl/registry.py`: Hash-verified release loader (`RLModelRegistry`) with thread-safe CPU warmup.
- `src/rl/train.py`: End-to-end chronological out-of-fold specialist fitting and PPO optimization pipeline.

### Training on WSL / GPU

`requirements_rl.txt` pins the RL training dependencies. To launch a training run on WSL:

```bash
bash scripts/run_rl_wsl.sh 20261022-rl-01
```

### Exporting & Running the Standalone Submission Package

The verified release `ppo-20261022T034824Z-5ab6610b` is stored in `artifacts/rl_runs/20261022-rl-01/release/`. You can also export any verified release directory into a standalone offline package using `tools/export_rl_submission.py`:

```bash
python -m tools.export_rl_submission \
  --release-root artifacts/rl_runs/20261022-rl-01/release/rl_releases \
  --release-id ppo-20261022T034824Z-5ab6610b \
  --output /path/to/new_submission_dir
```

To run the standalone PPO FastAPI service (`POST /predict` only):

```bash
QUANT_RL_ROOT="$PWD/artifacts/rl_runs/20261022-rl-01/release/rl_releases" \
  python -m uvicorn starter.rl_server:app --host 127.0.0.1 --port 8745
```
