import time
import torch

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Function to train one epoch
    Args:
        model: Pytorch model to train
        loader: DataLoader (train set)
        optimizer: Optimizer
        criterion: loss function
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

    if not total_count:
        raise ValueError("Training loader yielded no samples")
    return total_loss / total_count

def evaluate(model, loader, criterion, device, return_preds=False):
    """
    Args:
        model: Pytorch model to train
        loader: DataLoader (validation or test set)
        criterion: loss function
        device: CPU or CUDA
        return_preds: whether to return predictions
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

    if not total_count:
        raise ValueError("Evaluation loader yielded no samples")
    mean_loss = total_loss / total_count

    avg_sample_time = total_forward_time / total_count

    if return_preds:
        return mean_loss, preds, gts, avg_sample_time
    else:
        return mean_loss
