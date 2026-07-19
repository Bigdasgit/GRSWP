import os
from datetime import datetime

from config.path import LOGS_DIR

def init_log(model_name, epochs, batch_size, learning_rate):
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_file = LOGS_DIR / f"log_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(log_file, "w") as f:
        f.write(f"[MODEL] {model_name}\n")
        f.write(f"[Hyperparameters] Epochs: {epochs}, Batch Size: {batch_size}, Learning Rate: {learning_rate}\n")
    return log_file

def log(msg, log_file):
    print(msg, flush=True)
    with open(log_file, "a") as f:
        f.write(msg + "\n")