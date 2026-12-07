"""Обучение классификатора (в т. ч. дистилляция, перевзвешивание групп,
состязательное обучение) и автоэнкодера."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import config as C
from .dataset import Split, load_norm, normalize
from .models import ConvAutoencoder, FaultCNN


def seed_everything(seed: int = C.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensor(split: Split) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = load_norm()
    return torch.from_numpy(normalize(split.x, mean, std)), torch.from_numpy(split.y)


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch: int = 1024) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((predict_logits(model, x).argmax(1) == y).float().mean())


def fgsm(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """FGSM в нормализованном пространстве (eps — в долях стандартного отклонения датчика)."""
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).detach()


def pgd(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float, steps: int = 10,
        alpha: float | None = None) -> torch.Tensor:
    alpha = alpha or 2.5 * eps / steps
    x0 = x.clone()
    adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        (grad,) = torch.autograd.grad(loss, adv)
        adv = adv.detach() + alpha * grad.sign()
        adv = torch.min(torch.max(adv, x0 - eps), x0 + eps)
    return adv.detach()


def train_classifier(
    train: Split,
    val: Split,
    channels: tuple[int, int, int],
    epochs: int = 14,
    lr: float = 2e-3,
    batch: int = 256,
    sample_weight: np.ndarray | None = None,
    teacher: nn.Module | None = None,
    kd_temperature: float = 3.0,
    kd_alpha: float = 0.7,
    adv_eps: float | None = None,
    adv_steps: int = 1,
    init: nn.Module | None = None,
    after_step=None,
    seed: int = C.SEED,
    verbose: bool = True,
) -> tuple[FaultCNN, dict]:
    """Обучить классификатор. Возвращает модель с лучшей точностью на валидации."""
    seed_everything(seed)
    x_tr, y_tr = to_tensor(train)
    x_va, y_va = to_tensor(val)
    model = init if init is not None else FaultCNN(channels)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = (len(x_tr) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    weights = None if sample_weight is None else torch.from_numpy(sample_weight.astype(np.float32))
    if teacher is not None:
        teacher.eval()
    gen = torch.Generator().manual_seed(seed)
    best_acc, best_state, history = -1.0, None, []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=gen)
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb, yb = x_tr[idx], y_tr[idx]
            if adv_eps:
                # половина пакета заменяется состязательными примерами
                half = len(xb) // 2
                model.eval()
                attack = fgsm(model, xb[:half], yb[:half], adv_eps) if adv_steps == 1 else pgd(
                    model, xb[:half], yb[:half], adv_eps, steps=adv_steps)
                xb = torch.cat([attack, xb[half:]])
                model.train()
            logits = model(xb)
            loss_vec = F.cross_entropy(logits, yb, reduction="none")
            loss = (loss_vec * weights[idx]).sum() / weights[idx].sum() if weights is not None else loss_vec.mean()
            if teacher is not None:
                with torch.no_grad():
                    soft = F.softmax(teacher(xb) / kd_temperature, dim=1)
                kd = F.kl_div(F.log_softmax(logits / kd_temperature, dim=1), soft, reduction="batchmean")
                loss = (1 - kd_alpha) * loss + kd_alpha * kd * kd_temperature**2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if after_step is not None:
                after_step(model)
            total += float(loss) * len(idx)
        acc = accuracy(model, x_va, y_va)
        history.append({"epoch": epoch + 1, "loss": total / len(x_tr), "val_acc": acc})
        if verbose:
            print(f"  эпоха {epoch + 1:2d}/{epochs}  loss={total / len(x_tr):.4f}  val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, {"val_acc": best_acc, "train_seconds": time.perf_counter() - t0, "history": history}


def train_autoencoder(train: Split, val: Split, epochs: int = 20, lr: float = 2e-3,
                      batch: int = 256, seed: int = C.SEED, verbose: bool = True):
    """Автоэнкодер обучается только на исправных окнах."""
    seed_everything(seed)
    mean, std = load_norm()
    x_tr = torch.from_numpy(normalize(train.x[train.y == 0], mean, std))
    x_va = torch.from_numpy(normalize(val.x[val.y == 0], mean, std))
    model = ConvAutoencoder()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    steps = epochs * ((len(x_tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=gen)
        for i in range(0, len(perm), batch):
            xb = x_tr[perm[i:i + batch]]
            loss = F.mse_loss(model(xb), xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(F.mse_loss(model(x_va), x_va))
        history.append({"epoch": epoch + 1, "val_mse": val_loss})
        if verbose and (epoch + 1) % 5 == 0:
            print(f"  эпоха {epoch + 1:2d}/{epochs}  val_mse={val_loss:.4f}")
    model.eval()
    return model, {"val_mse": history[-1]["val_mse"], "history": history}


@torch.no_grad()
def reconstruction_error(model: nn.Module, x: torch.Tensor, batch: int = 1024) -> np.ndarray:
    """Ошибка восстановления по датчикам: массив (N, N_SENSORS)."""
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        out.append(((model(xb) - xb) ** 2).mean(dim=2))
    return torch.cat(out).numpy()
