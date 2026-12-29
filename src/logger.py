import os
from datetime import datetime
from uuid import uuid4

from config.path import LOGS_DIR

def init_log(model_name, epochs, batch_size, learning_rate):
    os.makedirs(LOGS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{model_name}_{stamp}_{uuid4().hex[:8]}"
    log_file = LOGS_DIR / f"log_{run_id}.txt"
    with open(log_file, "x") as f:
        f.write(f"[MODEL] {model_name}\n")
        f.write(f"[Hyperparameters] Epochs: {epochs}, Batch Size: {batch_size}, Learning Rate: {learning_rate}\n")
    return log_file

def log(msg, log_file):
    print(msg, flush=True)
    with open(log_file, "a") as f:
        f.write(msg + "\n")
