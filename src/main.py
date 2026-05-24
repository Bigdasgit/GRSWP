import pandas as pd
import os
import gc
import time
import wandb
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import *
from logger import init_log, log
from utils import *

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default='inception', help="backbone")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--hidden_dim", type=int, default=512, help='tabMLP hidden emb_dim')
    parser.add_argument("--tab_out_dim", type=int, default=64, help='tabular feature emb_dim')
    parser.add_argument("--fusion_dim", type=int, default=64, help='fusion dim')
    parser.add_argument("--patience", type=int, default=20, help='early stopping patience')
    parser.add_argument("--node_proj_dim", type=int, default=64, help='node_proj_dim')
    # view type
    parser.add_argument("--view_type", type=str, default="base", choices=["base", "agg_emb", "agg_img", "attn_emb", "agg_emb_attn", "random"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def setup_logging(args):
    """
    실험 로깅 환경 초기화 및 로그 파일 반환
    """
    check_name = f'cl_view2_og_{args.view_type}_hd{args.hidden_dim}_{args.tab_out_dim}_pd{args.node_proj_dim}_fd{args.fusion_dim}_lr{args.lr}_dr{args.dropout}_bs{args.batch_size}_seed{args.seed}'

    # 로그 파일 초기화
    log_file = init_log(check_name, args.epochs, args.batch_size, args.lr)
    log(f"hidden_dim: {args.hidden_dim}, tab_out_dim: {args.tab_out_dim}, "
        f"fusion_dim: {args.fusion_dim}, dropout: {args.dropout}", 
        log_file)
    
    return check_name, log_file

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    epoch 학습 함수
    Args:
        model: 학습할 Pytorch 모델
        loader: DataLoader (train set)
        optimizer: Optimizer
        criterion: 손실함수
        device: CPU or CUDA
    """
    model.train()
    total_loss, total_count = 0, 0

    for batch in loader:
        optimizer.zero_grad()
        img, tab, node_emb, y = batch
        img, tab, node_emb, y = img.to(device), tab.to(device), node_emb.to(device), y.to(device)
        pred = model(img, tab, node_emb)

        loss = criterion(pred.squeeze(1), y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_count += y.size(0)

    return total_loss / total_count

def evaluate(model, loader, criterion, device, return_preds=False):
    """
    Args:
        model: 학습할 Pytorch 모델
        loader: DataLoader (validation or test set)
        criterion: 손실함수
        device: CPU or CUDA
        return_preds: pred 결과 return 여부
    """
    model.eval()
    total_loss, total_count = 0, 0
    preds, gts = [], []

    total_forward_time = 0.0 # total inference time
    with torch.no_grad():
        for batch in loader:
            img, tab, node_emb, y = batch
            img, tab, node_emb, y = img.to(device), tab.to(device), node_emb.to(device), y.to(device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            start_time = time.time()

            pred = model(img, tab, node_emb)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()

            total_forward_time += (end_time - start_time)

            loss = criterion(pred.squeeze(1), y)
            total_loss += loss.item() * y.size(0)
            total_count += y.size(0)

            if return_preds:
                preds.extend(pred.squeeze(-1).tolist())
                gts.extend(y.tolist())

    mean_loss = total_loss / total_count

    avg_sample_time = total_forward_time / total_count

    if return_preds:
        return mean_loss, preds, gts, avg_sample_time
    else:
        return mean_loss

def main():
    # -----  Hyperparameter & argument parsing -----
    args = get_args()
    model_name = args.model
    epochs = args.epochs
    batch_size = args.batch_size
    learning_rate = args.lr
    hidden_dim = args.hidden_dim
    dropout_rate = args.dropout
    tab_out_dim = args.tab_out_dim
    fusion_dim = args.fusion_dim
    patience = args.patience

    embedding = f"with_view2_og_{args.view_type}"
    image_dir = "data/all_footprint"                   # footprint image 경로
    ckpt_dir = "ckpt_w_proj_node_" + embedding          # model checkpoint 저장 경로
    infer_dir = "infer_w_proj_node_" + embedding        # inference 파일 저장 경로
    
    check_name, log_file = setup_logging(args)
    check_name += embedding
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)
    
    wandb.init(
        project="multi_only_cl_view2_og",     
        name=f"{check_name}",            
        config={
            "model": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": learning_rate,
            "dropout": dropout_rate,
            "hidden_dim": hidden_dim,
            "tab_out_dim": tab_out_dim,
            "node_proj_dim": args.node_proj_dim,
            "fusion_dim": fusion_dim,
            "view_type": args.view_type,
            "seed": args.seed
        }
    )
    
    # ----- Load dataset -----
    train_df = pd.read_pickle(f"data/ds_data/train_w_emb_{embedding}.pkl")
    val_df   = pd.read_pickle(f"data/ds_data/val_w_emb_{embedding}.pkl")
    test_df  = pd.read_pickle(f"data/ds_data/test_w_emb_{embedding}.pkl")

    target_col = 'grip'

    # spec feature columns
    with open("config/spec_columns.json", "r") as f:
        cols = json.load(f)
    numerical_cols = cols["numerical_cols"] # 수치형 컬럼
    nominal_cols = cols["nominal_cols"]     # 범주형 컬럼

    # feature 전처리
    train_df, val_df, test_df, part_cols = preprocess(
        train_df, val_df, test_df, numerical_cols, nominal_cols, log_file
    )
    
    # model, data 로드
    model, train_loader, val_loader, test_loader = build_model_and_dataloaders2(
        model_name, hidden_dim, tab_out_dim, fusion_dim,
        dropout_rate, device, train_df, val_df, test_df,
        image_dir, target_col, 
        numerical_cols, nominal_cols, part_cols, 
        batch_size, args.node_proj_dim, g
    )

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.L1Loss()

    best_mae = float('inf')
    count = 0

    # logging
    log("Before training loop", log_file)
    log(f"Model device: {next(model.parameters()).device}", log_file)
    log(f"Train loader length: {len(train_loader)}", log_file)
    log(f"Val loader length: {len(val_loader)}", log_file)
    log(f"Test loader length: {len(test_loader)}", log_file)

    train_start = time.time()
    # ----- Train & Validation loop -----
    for epoch in range(epochs):
        epoch_start = time.time()

        # train
        train_mae = train_one_epoch(model, train_loader, optimizer, criterion, device)

        # validation
        val_mae = evaluate(model, val_loader, criterion, device)

        # 모델 저장
        if val_mae < best_mae:
            best_mae = val_mae
            count = 0
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), f"{ckpt_dir}/best_{check_name}.pth")
            log(f"[Model Saved] Epoch {epoch+1}, Val MAE: {val_mae:.4f}", log_file)
        else:
            count += 1
            log(f"[No Improvement] Count: {count}/{patience}", log_file)
            if count >= patience: # early stopping
                log(f"[Early Stopping] No improvement for {patience} epochs. Stopping", log_file)
                break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        epoch_time = time.time() - epoch_start
        log(f"[Epoch {epoch+1}/{epochs}] Time: {epoch_time:.2f} sec | Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f}", log_file)
        wandb.log({"epoch": epoch + 1, "train_mae": train_mae, "val_mae": val_mae})

    train_time = time.time() - train_start
    log(f"[Time] {train_time:.2f} sec", log_file)

    # load best_model for test
    model.load_state_dict(torch.load(f"{ckpt_dir}/best_{check_name}.pth", map_location=device))

    infer_start = time.time()
    # test
    test_mae, preds, gts, avg_sample_time = evaluate(model, test_loader, criterion, device, return_preds=True)
    infer_time = time.time() - infer_start

    avg_sample_ms = avg_sample_time * 1000 # ms 단위 변환
    
    # test 성능
    _, test_rmse, test_r2, test_rsq = calc_metric(gts, preds)
    log(f"[Test] Total Time: {infer_time:.2f} sec | Per-sample: {avg_sample_ms:.2f} ms| Test MAE {test_mae:.4f} | Test RMSE {test_rmse:.4f} | Test R2 score {test_r2:.4f} | Test RSQ {test_rsq:.4f}", log_file)
    wandb.log({"Test_MAE": test_mae, 
               "Test_RMSE": test_rmse,  
               "Test_R2": test_r2, 
               "Test_RSQ": test_rsq,
               "Per_Sample_Latency(ms)": avg_sample_ms
               })
    wandb.finish()

    # test result
    result_df = pd.DataFrame({"prediction": preds, "ground_truth": gts})
    
    os.makedirs(infer_dir, exist_ok=True)
    result_path = f"{infer_dir}/prediction_{check_name}.csv"
    result_df.to_csv(result_path, index=False)
    print(f"[Saved] {result_path}")
    
if __name__ == '__main__':
    main()
