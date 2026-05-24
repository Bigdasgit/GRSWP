import os
from datetime import datetime

def init_log(model_name, epochs, batch_size, learning_rate):
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"log_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(log_file, "w") as f:
        f.write(f"[MODEL] {model_name}\n")
        f.write(f"[Hyperparameters] Epochs: {epochs}, Batch Size: {batch_size}, Learning Rate: {learning_rate}\n")
    return log_file

def log(msg, log_file):
    print(msg, flush=True)
    with open(log_file, "a") as f:
        f.write(msg + "\n")