import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict
from PIL import Image
import os
import copy
try:
    from tqdm.auto import tqdm
except ImportError:
    from tqdm import tqdm
from time import time


def get_dataset_statistics(dataset: torch.utils.data.Dataset) -> Tuple[List, List]:
    '''Function, that calculates mean and std of a dataset (pixelwise).
    Expects the dataset to return tensors in [0, 1] range (i.e. use ToTensor() transform).
    Return:
        tuple of Lists of floats. len of each list should equal to number of input image/tensor channels
    '''
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    channel_sum = torch.zeros(3)
    channel_sum_sq = torch.zeros(3)
    num_pixels = 0
    for data, _ in loader:
        if not isinstance(data, torch.Tensor) or data.dim() != 4:
            continue
        B, C, H, W = data.shape
        channel_sum += data.sum(dim=[0, 2, 3])
        channel_sum_sq += (data ** 2).sum(dim=[0, 2, 3])
        num_pixels += B * H * W
    if num_pixels == 0:
        return [0., 0., 0.], [1., 1., 1.]
    mean = channel_sum / num_pixels
    std = (channel_sum_sq / num_pixels - mean ** 2).clamp(min=1e-8).sqrt()
    return mean.tolist(), std.tolist()


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation: recalibrates channel responses via global context."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class _ResBlock(nn.Module):
    """Residual block with SE channel attention: two 3x3 convs + skip connection."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.se    = _SEBlock(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.shortcut(x))


class SimpleCNN(nn.Module):
    """
    SE-ResNet style classifier.
    Wider stem (64 ch), four stages [2,2,3,2] with SE-residual blocks,
    channels 64->128->256->512. Regularised with BatchNorm and Dropout.
    """
    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            # Stem: 128 -> 32
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),  # 64
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                      # 32
            # Stage 1 – 64 ch, 32x32 (no downsampling)
            _ResBlock(64,  64,  stride=1),
            _ResBlock(64,  64,  stride=1),
            # Stage 2 – 128 ch, 16x16
            _ResBlock(64,  128, stride=2),
            _ResBlock(128, 128, stride=1),
            # Stage 3 – 256 ch, 8x8  (3 blocks for more capacity)
            _ResBlock(128, 256, stride=2),
            _ResBlock(256, 256, stride=1),
            _ResBlock(256, 256, stride=1),
            # Stage 4 – 512 ch, 4x4
            _ResBlock(256, 512, stride=2),
            _ResBlock(512, 512, stride=1),
            nn.Dropout2d(0.1),
        )
        self.clf = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(512, num_classes),
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Shape:
        - Input  :math:`(B, C, H, W)`
        - Output :math:`(B, NC)`, where NC is num_classes
        """
        x = self.features(input)
        return self.clf(x)


def weight_init(m: nn.Module) -> None:
    '''Kaiming He init for Conv2d / Linear; ones/zeros for BatchNorm.'''
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def train_and_val_single_epoch(model: torch.nn.Module,
                               train_loader: torch.utils.data.DataLoader,
                               val_loader: torch.utils.data.DataLoader,
                               optim: torch.optim.Optimizer,
                               loss_fn: torch.nn.Module,
                               epoch_idx: int = 0,
                               lr_scheduler=None,
                               writer=None,
                               device: torch.device = torch.device('cpu'),
                               additional_params: Dict = {}) -> torch.nn.Module:
    '''Trains the model for one full pass over train_loader, then validates.
    Logs loss (and optionally accuracy) to TensorBoard writer if provided.
    Returns the model (still on device).'''

    do_acc = additional_params.get('with_acc', False)
    num_batches = len(train_loader)

    model = model.to(device)

    # --- baseline validation before any training (epoch 0 only) ---
    if epoch_idx == 0:
        val_loss, val_out = validate(model, val_loader, loss_fn, device, additional_params)
        model = model.to(device)
        if writer is not None:
            writer.add_scalar("Loss/val", val_loss, 0)
            if do_acc:
                writer.add_scalar("Accuracy/val", val_out['acc'], 0)
        print(f"[Before training] val_loss={val_loss:.4f}" +
              (f"  val_acc={val_out['acc']:.4f}" if do_acc else ""))

    # --- training loop ---
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for idx, (data, labels) in tqdm(enumerate(train_loader), total=num_batches):
        data   = data.to(device)
        labels = labels.to(device)

        optim.zero_grad()
        outputs = model(data)
        loss = loss_fn(outputs, labels)
        loss.backward()
        # gradient clipping helps stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optim.step()

        if lr_scheduler is not None:
            lr_scheduler.step()

        running_loss += loss.item()
        if do_acc:
            _, predicted = outputs.max(1)
            running_correct += predicted.eq(labels).sum().item()
            running_total   += labels.size(0)

        if writer is not None:
            global_step = epoch_idx * num_batches + idx + 1
            writer.add_scalar("Loss/train", loss.item(), global_step)
            if lr_scheduler is not None:
                lrs = lr_scheduler.get_last_lr()
                writer.add_scalar("LR", lrs[0], global_step)

    avg_train_loss = running_loss / num_batches
    train_acc = running_correct / running_total if (do_acc and running_total > 0) else 0.0

    # --- end-of-epoch validation ---
    val_loss, val_out = validate(model, val_loader, loss_fn, device, additional_params)
    model = model.to(device)

    if writer is not None:
        global_step = (epoch_idx + 1) * num_batches
        writer.add_scalar("Loss/val", val_loss, global_step)
        if do_acc:
            writer.add_scalar("Accuracy/val", val_out['acc'], global_step)

    msg = (f"Epoch {epoch_idx}: train_loss={avg_train_loss:.4f}"
           + (f"  train_acc={train_acc:.4f}" if do_acc else "")
           + f"  val_loss={val_loss:.4f}"
           + (f"  val_acc={val_out['acc']:.4f}" if do_acc else ""))
    print(msg)

    return model


def lr_find(model: torch.nn.Module,
            train_dl: torch.utils.data.DataLoader,
            loss_fn: torch.nn.Module,
            min_lr: float = 1e-7,
            max_lr: float = 100,
            steps: int = 50) -> Tuple:
    '''Sweeps learning rate exponentially from min_lr to max_lr over `steps` mini-batches.
    Saves and restores model weights so training state is not affected.
    Returns (losses, lrs) as numpy arrays.'''

    # save state
    saved_state = copy.deepcopy(model.state_dict())
    device = next(model.parameters()).device

    lrs     = np.logspace(np.log10(min_lr), np.log10(max_lr), steps)
    losses  = np.zeros(steps)

    # temporary SGD – we override lr each step
    opt = torch.optim.SGD(model.parameters(), lr=min_lr)

    data_iter = iter(train_dl)
    model.train()
    smoothed_loss = None
    beta = 0.9  # exponential smoothing

    for i, lr in enumerate(lrs):
        for pg in opt.param_groups:
            pg['lr'] = float(lr)

        try:
            data, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dl)
            data, labels = next(data_iter)

        data   = data.to(device)
        labels = labels.to(device)

        opt.zero_grad()
        outputs = model(data)
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()

        val = loss.item()
        smoothed_loss = val if smoothed_loss is None else beta * smoothed_loss + (1 - beta) * val
        losses[i] = smoothed_loss

        # stop early if loss explodes
        if np.isnan(val) or val > 1e4:
            losses[i:] = smoothed_loss
            break

    # restore original weights
    model.load_state_dict(saved_state)

    return losses, lrs


def validate(model: torch.nn.Module,
             val_loader: torch.utils.data.DataLoader,
             loss_fn: torch.nn.Module,
             device: torch.device = torch.device('cpu'),
             additional_params: Dict = {}) -> Tuple[float, Dict]:
    '''Runs the model over the full validation set.
    Returns (avg_loss, {"acc": accuracy}) where accuracy is 0 if with_acc not set.'''
    print("Starting validation")
    do_acc = additional_params.get('with_acc', False)

    model = model.to(device)
    model.eval()

    total_loss = 0.0
    correct = 0
    total   = 0

    for idx, (data, labels) in tqdm(enumerate(val_loader), total=len(val_loader)):
        with torch.no_grad():
            data   = data.to(device)
            labels = labels.to(device)
            outputs = model(data)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item()
            if do_acc:
                _, predicted = outputs.max(1)
                correct += predicted.eq(labels).sum().item()
                total   += labels.size(0)

    avg_loss = total_loss / len(val_loader)
    acc = correct / total if (do_acc and total > 0) else 0.0
    return avg_loss, {'acc': acc}


class TestFolderDataset(torch.utils.data.Dataset):
    '''Reads all images from a folder (no labels). Stores sorted filenames in self.fnames.'''
    EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')

    def __init__(self, folder_name: str, transform=None):
        self.folder_name = folder_name
        self.transform   = transform
        self.fnames = sorted(
            f for f in os.listdir(folder_name)
            if os.path.splitext(f)[1].lower() in self.EXTENSIONS
        )

    def __getitem__(self, index: int):
        img_path = os.path.join(self.folder_name, self.fnames[index])
        img = Image.open(img_path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img

    def __len__(self) -> int:
        return len(self.fnames)


def get_predictions(model: torch.nn.Module,
                    test_dl: torch.utils.data.DataLoader) -> torch.Tensor:
    '''Predicts class index for every image in test_dl.
    Output shape: [N, 1], where N is the total number of images.'''
    device = next(model.parameters()).device
    model.eval()
    all_preds = []

    for batch in test_dl:
        # DataLoader may return just images (no labels) or (images, labels)
        data = batch[0] if isinstance(batch, (list, tuple)) else batch
        with torch.no_grad():
            data = data.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)
            all_preds.append(predicted.cpu())

    return torch.cat(all_preds).unsqueeze(1)
