"""Training pipeline and ablation experiment runner for Multi-Asset LSTM & 8-Model Specialist Ensemble.

Supports automatic hardware detection (CUDA for WSL/Linux, MPS for macOS, CPU fallback).
Includes custom training loop with gradient clipping, LR scheduling, early stopping,
and cross-sectional ranking regularization.
"""
from pathlib import Path
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import prepare_splits, TimeSeriesDataset
from src.features import ASSETS, extract_api_sequence
from src.models import MultiAssetLSTM, ZeroReturnBaseline, HistoricalMeanBaseline
from src.ensemble import EightModelEnsemble, NeuralAssetSpecialist, CrashGatekeeperModel, build_domain_specialist
from src.allocation import HighConvictionRuleEngine, PORTFOLIO_KEYS, clean_and_normalize_weights

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"

class HybridPortfolioLoss(nn.Module):
    """Combines Smooth L1 point loss with Cross-Sectional Pairwise Ranking & Cosine IC Loss."""
    def __init__(self, beta: float = 0.01, rank_weight: float = 0.35, ic_weight: float = 0.10):
        super().__init__()
        self.huber = nn.SmoothL1Loss(beta=beta)
        self.rank_weight = rank_weight
        self.ic_weight = ic_weight

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_point = self.huber(preds, targets)
        if preds.ndim == 2 and preds.shape[1] > 1:
            diff_pred = preds.unsqueeze(2) - preds.unsqueeze(1)
            diff_true = targets.unsqueeze(2) - targets.unsqueeze(1)
            sign_true = torch.sign(diff_true)
            loss_rank = torch.relu(-sign_true * diff_pred + 0.002).mean()

            pred_c = preds - preds.mean(dim=1, keepdim=True)
            true_c = targets - targets.mean(dim=1, keepdim=True)
            cos_sim = nn.functional.cosine_similarity(pred_c, true_c, dim=1).mean()
            loss_ic = 1.0 - cos_sim
            return loss_point + self.rank_weight * loss_rank + self.ic_weight * loss_ic
        return loss_point

def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    dir_acc = float(np.mean((np.sign(y_pred) == np.sign(y_true)).astype(float)))
    return {"mse": mse, "mae": mae, "dir_acc": dir_acc}

def train_one_epoch(model, loader, optimizer, criterion, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_trues = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            total_loss += loss.item() * len(X_batch)
            all_preds.append(preds.cpu().numpy())
            all_trues.append(y_batch.cpu().numpy())
            
    val_loss = total_loss / len(loader.dataset)
    y_preds = np.vstack(all_preds)
    y_trues = np.vstack(all_trues)
    metrics = compute_metrics(y_trues, y_preds)
    metrics["loss"] = val_loss
    return metrics, y_preds, y_trues

def fit_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=60,
    lr=1e-3,
    weight_decay=1e-4,
    patience=15,
    loss_fn="smooth_l1",
    save_path=None,
):
    if loss_fn == "hybrid":
        criterion = HybridPortfolioLoss(beta=0.01)
    elif loss_fn == "smooth_l1":
        criterion = nn.SmoothL1Loss(beta=0.01)
    else:
        criterion = nn.MSELoss()
    eval_criterion = nn.SmoothL1Loss(beta=0.01) if loss_fn != "mse" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_mae": [], "val_dir_acc": []}
    
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics, _, _ = evaluate(model, val_loader, eval_criterion, device)
        scheduler.step()
        
        val_loss = val_metrics["loss"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_metrics["mae"])
        history["val_dir_acc"].append(val_metrics["dir_acc"])
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
                
    if save_path and Path(save_path).exists():
        model.load_state_dict(torch.load(save_path, map_location=device))
        
    return model, history, best_epoch

def train_single_specialist(
    net: nn.Module,
    X_train: np.ndarray,
    y_train_asset: np.ndarray,
    X_val: np.ndarray,
    y_val_asset: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 64,
    history: dict | None = None,
) -> nn.Module:
    criterion = nn.SmoothL1Loss(beta=0.01)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    
    train_ds = torch.utils.data.TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train_asset, dtype=torch.float32)
    )
    val_ds = torch.utils.data.TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val_asset, dtype=torch.float32)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    best_loss = float("inf")
    best_state = None
    
    net.to(device)
    for epoch in range(1, epochs + 1):
        net.train()
        epoch_train_loss = 0.0
        epoch_lr = optimizer.param_groups[0]["lr"]
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = net(bx)
            loss = criterion(preds, by)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if history is not None:
                epoch_train_loss += loss.item() * len(bx)
        scheduler.step()
        
        net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = net(bx)
                val_loss += criterion(preds, by).item() * len(bx)
        val_loss /= len(val_ds)

        if history is not None:
            history.setdefault("epochs", []).append(epoch)
            history.setdefault("train_loss", []).append(epoch_train_loss / len(train_ds))
            history.setdefault("val_loss", []).append(val_loss)
            history.setdefault("learning_rate", []).append(epoch_lr)
            if epoch % 5 == 0:
                asset_label = history.get("asset", "specialist")
                print(
                    f"[{asset_label}] epoch {epoch}/{epochs}: "
                    f"train_loss={history['train_loss'][-1]:.8f} "
                    f"val_loss={val_loss:.8f} lr={epoch_lr:.8g}"
                )
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

            if history is not None:
                history["best_epoch"] = epoch
                history["best_val_loss"] = best_loss


    if best_state is not None:
        net.load_state_dict(best_state)
    return net

def train_eight_model_ensemble(
    splits: dict,
    device: torch.device,
    epochs: int = 30,
    save_dir: Path = ARTIFACTS_DIR / "ensemble"
) -> EightModelEnsemble:
    print("\n=======================================================")
    print(">>> TRAINING 8-MODEL SPECIALIST ENSEMBLE ARCHITECTURE <<<")
    print("=======================================================")
    
    X_train = splits["train_dataset"].X.numpy()
    y_train = splits["train_dataset"].y.numpy()
    X_val = splits["val_dataset"].X.numpy()
    y_val = splits["val_dataset"].y.numpy()
    y_crash_train = splits["y_crash_train"]
    
    input_dim = X_train.shape[2]
    seq_len = X_train.shape[1]
    
    ensemble = EightModelEnsemble(input_dim=input_dim, seq_len=seq_len, alpha_neural=0.50)
    X_train_tabular = X_train[:, -1, :]
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    
    for i, asset in enumerate(ASSETS):
        print(f"[Specialist {i+1}/8] Training dedicated neural & subspace models for {asset}...")
        y_train_a = y_train[:, i]
        y_val_a = y_val[:, i]
        
        # 1. Neural Specialist
        train_single_specialist(
            ensemble.neural_specialists[asset],
            X_train, y_train_a,
            X_val, y_val_a,
            device=device,
            epochs=epochs
        )
        ensemble.neural_specialists[asset].eval()
        with torch.no_grad():
            tr_preds = ensemble.neural_specialists[asset](X_train_tensor).cpu().numpy()
        ensemble.neural_stats[asset] = {
            "mean": float(np.mean(tr_preds)),
            "std": max(float(np.std(tr_preds)), 1e-5),
        }
        
        # 2. Domain-Matched Subspace Specialist
        ensemble.gbdt_specialists[asset] = build_domain_specialist(asset, input_dim).fit(X_train_tabular, y_train_a)
        
    # Model 8: Crash Gatekeeper
    print("[Specialist 8/8] Fitting Model 8 Crash / Systemic Risk Gatekeeper...")
    ensemble.crash_gatekeeper.fit(X_train_tabular, y_crash_train)
    
    ensemble.save_ensemble(save_dir)
    print(f"8-Model Specialist Ensemble successfully trained and saved to {save_dir}!")
    return ensemble

def tune_rule_engine_on_validation(
    ensemble: EightModelEnsemble,
    splits: dict,
    device: torch.device
) -> dict:
    print("\n--- Tuning High-Conviction Rule Engine on Validation Split (2018–2020) ---")
    df = splits["df_raw"]
    scaler = splits["scaler"]
    
    val_mask = (df["date"].dt.year >= 2018) & (df["date"].dt.year <= 2020)
    val_indices = df[val_mask].index.tolist()
    first_val_idx, last_val_idx = val_indices[0], val_indices[-1]
    
    rebal_decision_indices = []
    curr = first_val_idx
    while curr < last_val_idx:
        rebal_decision_indices.append(curr)
        curr += 21
        
    first_exec_idx = rebal_decision_indices[0] + 1
    dates_sim = df.loc[first_exec_idx:last_val_idx, "date"].reset_index(drop=True)
    n_days = len(dates_sim)
    n_years = n_days / 252.0
    
    grid = [
        {"top_k": 2, "max_asset_weight": 0.85, "crash_threshold": 0.50, "temperature": 0.08},
        {"top_k": 2, "max_asset_weight": 0.80, "crash_threshold": 0.50, "temperature": 0.08},
        {"top_k": 2, "max_asset_weight": 0.75, "crash_threshold": 0.45, "temperature": 0.08},
        {"top_k": 2, "max_asset_weight": 0.70, "crash_threshold": 0.40, "temperature": 0.10},
    ]
    
    decision_signals = {}
    for d_idx in rebal_decision_indices:
        e_idx = d_idx + 1
        if e_idx > last_val_idx:
            break
        slice_252 = df.iloc[d_idx - 251 : d_idx + 1].copy()
        history_dicts = slice_252.to_dict(orient="records")
        x_seq = extract_api_sequence(history_dicts, scaler, seq_len=ensemble.seq_len)
        latest_feat = x_seq[0, -1, :]
        scores, crash_p = ensemble.predict_scores_and_risk(x_seq, latest_feat, device=device)
        decision_signals[e_idx] = (scores, crash_p, slice_252)
        
    best_sharpe = -999.0
    best_config = grid[0]
    best_metrics = {}
    
    for cfg in grid:
        engine = HighConvictionRuleEngine(
            top_k=cfg["top_k"],
            temperature=cfg["temperature"],
            max_asset_weight=cfg["max_asset_weight"],
            crash_threshold=cfg["crash_threshold"],
        )
        
        holdings = {"shares": {a: 0.0 for a in ASSETS}, "cash": 0.0}
        curr_val = 10000.0
        val_history = np.zeros(n_days)
        val_history[0] = curr_val
        
        sim_pos = 0
        for day_i in range(first_exec_idx, last_val_idx + 1):
            today_prices = df.loc[day_i, ASSETS].to_dict()
            
            if day_i in decision_signals:
                scores, crash_p, slice_252 = decision_signals[day_i]
                target_w = engine.allocate(scores, crash_p, slice_252)
                
                if sim_pos > 0:
                    curr_val = holdings["cash"] + sum(holdings["shares"][a] * today_prices[a] for a in ASSETS)
                else:
                    curr_val = 10000.0
                    
                for a in ASSETS:
                    holdings["shares"][a] = (target_w[a] * curr_val) / today_prices[a]
                holdings["cash"] = target_w["CASH"] * curr_val
                
            val = holdings["cash"] + sum(holdings["shares"][a] * today_prices[a] for a in ASSETS)
            val_history[sim_pos] = val
            sim_pos += 1
            
        tot_ret = (val_history[-1] / val_history[0]) - 1.0
        cagr = (1.0 + tot_ret) ** (1.0 / n_years) - 1.0
        daily_ret = pd.Series(val_history).pct_change().dropna()
        vol = daily_ret.std() * np.sqrt(252)
        sharpe = cagr / vol if vol > 0 else 0.0
        
        print(f"Rule Config: top_k={cfg['top_k']}, cap={cfg['max_asset_weight']}, crash_thresh={cfg['crash_threshold']} -> Val Sharpe: {sharpe:.2f}, CAGR: {cagr*100:.1f}%, TotRet: {tot_ret*100:.1f}%")
        
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_config = cfg
            best_metrics = {"val_sharpe": round(sharpe, 3), "val_cagr": round(cagr, 4), "val_total_ret": round(tot_ret, 4)}
            
    print(f"\n>>> Selected Best Rule Configuration: {best_config} with Val Sharpe: {best_sharpe:.2f} <<<")
    best_config_out = {**best_config, **best_metrics}
    with open(ARTIFACTS_DIR / "tuned_rule_engine.json", "w", encoding="utf-8") as f:
        json.dump(best_config_out, f, indent=2)
        
    return best_config_out

def run_experiment(device_str: str = "auto", epochs: int = 45, run_ablations: bool = True):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device(device_str)
    print(f"Executing training on compute device: {device}")
    
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Base split with default lookback L=60
    splits_60 = prepare_splits(seq_len=60, batch_size=64)
    train_loader = splits_60["train_loader"]
    val_loader = splits_60["val_loader"]
    test_loader = splits_60["test_loader"]
    scaler = splits_60["scaler"]
    
    scaler.save(ARTIFACTS_DIR / "scaler_params.json")
    print(f"Saved feature scaler params to {ARTIFACTS_DIR / 'scaler_params.json'}")

    # 2. Evaluate Non-Neural Baselines
    print("\n--- Evaluating Forecasting Baselines ---")
    y_train = splits_60["train_dataset"].y.numpy()
    y_test = splits_60["test_dataset"].y.numpy()
    X_test_arr = splits_60["test_dataset"].X.numpy()
    
    zero_base = ZeroReturnBaseline()
    zero_preds = zero_base.predict(X_test_arr)
    zero_metrics = compute_metrics(y_test, zero_preds)
    print(f"Zero Return Baseline -> Test MSE: {zero_metrics['mse']:.6f}, MAE: {zero_metrics['mae']:.4f}, DirAcc: {zero_metrics['dir_acc']:.2%}")
    
    hist_base = HistoricalMeanBaseline().fit(y_train)
    hist_preds = hist_base.predict(X_test_arr)
    hist_metrics = compute_metrics(y_test, hist_preds)
    print(f"Historical Mean Baseline -> Test MSE: {hist_metrics['mse']:.6f}, MAE: {hist_metrics['mae']:.4f}, DirAcc: {hist_metrics['dir_acc']:.2%}")

    # 3. Train Main Candidate Model (Hybrid Ranking + Smooth L1)
    print("\n--- Training Main Multi-Asset LSTM (L=60, H=64, Hybrid SmoothL1+Rank) ---")
    input_dim = len(scaler.feature_names)
    main_model = MultiAssetLSTM(input_dim=input_dim, hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    
    best_ckpt_path = ARTIFACTS_DIR / "model_val_best.pt"
    main_model, main_history, best_epoch = fit_model(
        main_model,
        train_loader,
        val_loader,
        device=device,
        epochs=epochs,
        lr=1e-3,
        patience=15,
        loss_fn="hybrid",
        save_path=best_ckpt_path,
    )
    print(f"Best validation epoch: {best_epoch}")
    
    criterion = nn.SmoothL1Loss(beta=0.01)
    test_metrics, test_preds, _ = evaluate(main_model, test_loader, criterion, device)
    print(f"Main LSTM -> Test MSE: {test_metrics['mse']:.6f}, MAE: {test_metrics['mae']:.4f}, DirAcc: {test_metrics['dir_acc']:.2%}")

    # Plot loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(main_history["train_loss"], label="Train Loss (Hybrid Smooth L1 + Ranking)", lw=1.8)
    plt.plot(main_history["val_loss"], label="Val Loss (Smooth L1)", lw=1.8)
    plt.axvline(best_epoch - 1, color="red", ls="--", label=f"Best Checkpoint (Ep {best_epoch})")
    plt.title("LSTM Training & Validation Loss Dynamics", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "loss_curves.png", dpi=300)
    plt.close()

    # 4. Systematic Ablation Study
    ablation_results = [
        {
            "Model / Configuration": "Zero Return Baseline",
            "Lookback L": "-",
            "Hidden Dim": "-",
            "Loss Function": "-",
            "Test MSE": zero_metrics["mse"],
            "Test MAE": zero_metrics["mae"],
            "Dir Accuracy (%)": f"{zero_metrics['dir_acc'] * 100:.1f}%",
        },
        {
            "Model / Configuration": "Historical Mean Baseline",
            "Lookback L": "-",
            "Hidden Dim": "-",
            "Loss Function": "-",
            "Test MSE": hist_metrics["mse"],
            "Test MAE": hist_metrics["mae"],
            "Dir Accuracy (%)": f"{hist_metrics['dir_acc'] * 100:.1f}%",
        },
        {
            "Model / Configuration": "MultiAssetLSTM (Main Candidate)",
            "Lookback L": 60,
            "Hidden Dim": 64,
            "Loss Function": "Hybrid Smooth L1",
            "Test MSE": test_metrics["mse"],
            "Test MAE": test_metrics["mae"],
            "Dir Accuracy (%)": f"{test_metrics['dir_acc'] * 100:.1f}%",
        },
    ]

    if run_ablations:
        print("\n--- Running Required Ablation Experiments ---")
        ablation_configs = [
            {"name": "Lookback Ablation L=30", "seq_len": 30, "hidden_dim": 64, "loss_fn": "smooth_l1"},
            {"name": "Lookback Ablation L=90", "seq_len": 90, "hidden_dim": 64, "loss_fn": "smooth_l1"},
            {"name": "Capacity Ablation H=32", "seq_len": 60, "hidden_dim": 32, "loss_fn": "smooth_l1"},
            {"name": "Capacity Ablation H=128", "seq_len": 60, "hidden_dim": 128, "loss_fn": "smooth_l1"},
            {"name": "Loss Ablation MSE", "seq_len": 60, "hidden_dim": 64, "loss_fn": "mse"},
        ]
        
        for cfg in ablation_configs:
            print(f"\nRunning ablation: {cfg['name']}...")
            splits_abl = prepare_splits(seq_len=cfg["seq_len"], batch_size=64)
            m = MultiAssetLSTM(
                input_dim=input_dim,
                hidden_dim=cfg["hidden_dim"],
                num_layers=2,
                dropout=0.2,
            ).to(device)
            ckpt = ARTIFACTS_DIR / f"abl_{cfg['seq_len']}_{cfg['hidden_dim']}_{cfg['loss_fn']}.pt"
            m, _, _ = fit_model(
                m,
                splits_abl["train_loader"],
                splits_abl["val_loader"],
                device=device,
                epochs=30,
                lr=1e-3,
                patience=10,
                loss_fn=cfg["loss_fn"],
                save_path=ckpt,
            )
            eval_crit = nn.SmoothL1Loss() if cfg["loss_fn"] == "smooth_l1" else nn.MSELoss()
            m_metrics, _, _ = evaluate(m, splits_abl["test_loader"], eval_crit, device)
            ablation_results.append({
                "Model / Configuration": cfg["name"],
                "Lookback L": cfg["seq_len"],
                "Hidden Dim": cfg["hidden_dim"],
                "Loss Function": cfg["loss_fn"].upper(),
                "Test MSE": m_metrics["mse"],
                "Test MAE": m_metrics["mae"],
                "Dir Accuracy (%)": f"{m_metrics['dir_acc'] * 100:.1f}%",
            })

    abl_df = pd.DataFrame(ablation_results)
    abl_df.to_csv(ARTIFACTS_DIR / "ablation_summary.csv", index=False)
    print("\n=== Ablation & Baseline Evaluation Summary ===")
    print(abl_df.to_string(index=False))

    # 5. Save Final Frozen Model and Architecture Config
    final_model_path = ARTIFACTS_DIR / "final_lstm.pt"
    torch.save(main_model.state_dict(), final_model_path)
    
    config = {
        "architecture": "MultiAssetLSTM",
        "input_dim": input_dim,
        "hidden_dim": 64,
        "num_layers": 2,
        "output_dim": 7,
        "dropout": 0.2,
        "seq_len": 60,
        "feature_names": scaler.feature_names,
    }
    with open(ARTIFACTS_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\nFinal model and configuration frozen at {final_model_path} and model_config.json!")

    # 6. Train 8-Model Specialist Ensemble Architecture and Tune Rule Engine on Validation
    ensemble = train_eight_model_ensemble(splits_60, device=device, epochs=min(epochs, 30))
    tuned_rules = tune_rule_engine_on_validation(ensemble, splits_60, device=device)
    print("\nTraining and validation tuning pipeline completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", help="Compute device: auto, cuda, mps, cpu")
    parser.add_argument("--epochs", type=int, default=45, help="Number of training epochs")
    parser.add_argument("--no-ablations", action="store_true", help="Skip ablation study to train fast")
    args = parser.parse_args()
    
    run_experiment(device_str=args.device, epochs=args.epochs, run_ablations=not args.no_ablations)
