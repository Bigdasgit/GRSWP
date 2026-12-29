import numpy as np
import pandas as pd
import os
import json
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from cli import positive_float, positive_int
from config.path import FOOTPRINT_IMG_DIR, SPEC_COLUMNS, TRAIN_DS_DATA, VAL_DS_DATA, TEST_DS_DATA, CKPT_DIR, INFER_DIR
from dataset import *
from logger import init_log, log
from trainer import train_one_epoch, evaluate
from utils import *

def get_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the multimodal wet grip regressor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="inception", help="Image backbone",
                        choices=["inception", "resnet", "efficientnet", "alexnet", "vggnet"])
    parser.add_argument("--epochs", type=positive_int, default=300, help="Maximum training epochs")
    parser.add_argument("--batch_size", type=positive_int, default=16, help="Samples per batch")
    parser.add_argument("--lr", type=positive_float, default=0.0001, help="Adam learning rate")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability for the tabular and fusion layers")
    parser.add_argument("--hidden_dim", type=int, default=1024, help='tabMLP hidden emb_dim')
    parser.add_argument("--tab_out_dim", type=int, default=512, help='tabular feature emb_dim')
    parser.add_argument("--fusion_dim", type=int, default=256, help='fusion dim')
    parser.add_argument("--patience", type=positive_int, default=20, help='early stopping patience')
    parser.add_argument("--proj_dim", type=int, default=256, help='shared projection dim for image/tab/node before fusion')
    parser.add_argument("--seed", type=int, default=42, help="Random seed for model and data loading")
    return parser.parse_args()

def setup_logging(args):
    """
    Initialize experiment logging environment and return the log file
    """
    log_file = init_log("grswp", args.epochs, args.batch_size, args.lr)
    check_name = log_file.stem.removeprefix("log_")
    log(f"model: {args.model}, hidden_dim: {args.hidden_dim}, tab_out_dim: {args.tab_out_dim}, "
        f"proj_dim: {args.proj_dim}, fusion_dim: {args.fusion_dim}, dropout: {args.dropout}",
        log_file)

    return check_name, log_file

def main():
    # -----  Hyperparameter & argument parsing -----
    args = get_args()

    check_name, log_file = setup_logging(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log(f"Run: {check_name} | Seed: {args.seed} | Device: {device}", log_file)
    set_seed(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)

    # ----- Load dataset -----
    train_df = pd.read_pickle(TRAIN_DS_DATA)
    val_df   = pd.read_pickle(VAL_DS_DATA)
    test_df  = pd.read_pickle(TEST_DS_DATA)

    for name, split in (("train", train_df), ("val", val_df), ("test", test_df)):
        if split.empty:
            raise ValueError(f"Empty {name} split. Check the split files before training.")

    target_col = 'grip'

    # spec feature columns
    with open(SPEC_COLUMNS, "r") as f:
        cols = json.load(f)
    numerical_cols = cols["numerical_cols"] # numerical columns
    nominal_cols = cols["nominal_cols"]     # categorical columns

    # feature preprocessing
    train_df, val_df, test_df, part_cols = preprocess(
        train_df, val_df, test_df, numerical_cols, nominal_cols, log_file
    )

    # load model & data
    model, train_loader, val_loader, test_loader = build_model_and_dataloaders(
        args.model, args.hidden_dim, args.tab_out_dim, args.fusion_dim,
        args.dropout, device, train_df, val_df, test_df,
        FOOTPRINT_IMG_DIR, target_col,
        numerical_cols, nominal_cols, part_cols,
        args.batch_size, g, args
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()

    checkpoint = CKPT_DIR / f"best_{check_name}.pth"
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
    for epoch in range(args.epochs):
        epoch_start = time.time()

        # train
        train_mae = train_one_epoch(model, train_loader, optimizer, criterion, device)

        # validation
        val_mae = evaluate(model, val_loader, criterion, device)

        # save model
        if val_mae < best_mae:
            best_mae = val_mae
            count = 0
            os.makedirs(CKPT_DIR, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
            log(f"[Model Saved] Epoch {epoch+1}, Val MAE: {val_mae:.4f}", log_file)
        else:
            count += 1
            log(f"[No Improvement] Count: {count}/{args.patience}", log_file)
            if count >= args.patience: # early stopping
                log(f"[Early Stopping] No improvement for {args.patience} epochs. Stopping", log_file)
                break

        epoch_time = time.time() - epoch_start
        log(f"[Epoch {epoch+1}/{args.epochs}] Time: {epoch_time:.2f} sec | Train MAE: {train_mae:.4f} | Val MAE: {val_mae:.4f}", log_file)

    train_time = time.time() - train_start
    log(f"[Time] {train_time:.2f} sec", log_file)

    # load best_model for test
    if not checkpoint.is_file():
        raise RuntimeError("No checkpoint saved for this run. Check validation MAE for non-finite values.")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    infer_start = time.time()
    # test
    test_mae, preds, gts, avg_sample_time = evaluate(model, test_loader, criterion, device, return_preds=True)
    infer_time = time.time() - infer_start

    avg_sample_ms = avg_sample_time * 1000 # convert to ms

    # test performance
    _, test_rmse, test_r2, test_rsq = calc_metric(gts, preds)
    rsq_text = f"{test_rsq:.4f}" if np.isfinite(test_rsq) else "N/A"
    log(f"[Test] Total Time: {infer_time:.2f} sec | Per-sample: {avg_sample_ms:.2f} ms| Test MAE {test_mae:.4f} | Test RMSE {test_rmse:.4f} | Test R2 score {test_r2:.4f} | Test RSQ {rsq_text}", log_file)

    # test result
    result_df = pd.DataFrame({"prediction": preds, "ground_truth": gts})

    os.makedirs(INFER_DIR, exist_ok=True)
    result_path = INFER_DIR / f"prediction_{check_name}.csv"
    result_df.to_csv(result_path, index=False)
    log(f"[Saved] {result_path}", log_file)

if __name__ == '__main__':
    main()
