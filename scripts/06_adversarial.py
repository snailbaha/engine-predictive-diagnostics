"""Устойчивость к состязательным атакам (подмена показаний датчиков).

Возмущение задаётся в долях стандартного отклонения датчика (eps), то есть
eps = 0,1 для температуры ОЖ — это примерно 2 °C, для оборотов — около 80 об/мин.

Сценарии:
  1) FGSM и PGD-10 по всем датчикам (атакующий контролирует CAN-шину);
  2) подмена одного датчика (атакующий подменил один узел);
  3) перенос атаки с FP32 на развёрнутую модель INT8;
  4) «маскировка» неисправности: доля неисправных окон, принятых за норму;
  5) защита: состязательное обучение на PGD-примерах (Madry et al.) и автоэнкодер как детектор атаки.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from engine_diag import config as C
from engine_diag.dataset import load_split
from engine_diag.models import STUDENT_CHANNELS, ConvAutoencoder, FaultCNN
from engine_diag.optimize import make_session, run
from engine_diag.plotting import BLUE, GREEN, GREY, ORANGE, RED, plt, save, setup
from engine_diag.train import fgsm, pgd, predict_logits, reconstruction_error, to_tensor, train_classifier

EPS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
N_EVAL = 3000
ADV_TRAIN_EPS = 0.1
ADV_TRAIN_STEPS = 5


def acc(pred: torch.Tensor, y: torch.Tensor) -> float:
    return float((pred == y).float().mean())


def masked_rate(pred: torch.Tensor, y: torch.Tensor) -> float:
    """Доля неисправных окон, которые модель назвала исправными."""
    faulty = y != 0
    return float((pred[faulty] == 0).float().mean())


def sweep(model, x, y) -> dict:
    out = {"fgsm": [], "pgd": [], "fgsm_masked": [], "pgd_masked": []}
    for eps in EPS:
        for name, attack in (("fgsm", fgsm), ("pgd", pgd)):
            adv = x if eps == 0 else attack(model, x, y, eps)
            pred = predict_logits(model, adv).argmax(1)
            out[name].append(acc(pred, y))
            out[f"{name}_masked"].append(masked_rate(pred, y))
    return out


def main() -> None:
    setup()
    torch.manual_seed(C.SEED)
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    x, y = to_tensor(test)
    x, y = x[:N_EVAL], y[:N_EVAL]

    student = FaultCNN(STUDENT_CHANNELS)
    student.load_state_dict(torch.load(C.MODELS_DIR / "student.pt"))
    student.eval()
    report: dict = {"eps": EPS, "n_eval": N_EVAL, "sensor_std": None}
    norm = json.loads((C.MODELS_DIR / "norm.json").read_text(encoding="utf-8"))
    report["sensor_std"] = dict(zip(C.SENSORS, norm["std"], strict=True))

    print("атаки на развёртываемую модель (дистиллированная):")
    report["student"] = sweep(student, x, y)

    print("состязательное обучение:")
    robust, info = train_classifier(train, val, STUDENT_CHANNELS, epochs=16, adv_eps=ADV_TRAIN_EPS,
                                    adv_steps=ADV_TRAIN_STEPS, verbose=False)
    torch.save(robust.state_dict(), C.MODELS_DIR / "student_robust.pt")
    report["robust"] = {**sweep(robust, x, y), "val_acc": info["val_acc"], "adv_train_eps": ADV_TRAIN_EPS,
                        "adv_train_steps": ADV_TRAIN_STEPS}

    # перенос PGD-примеров с FP32 на INT8
    sess = make_session(C.MODELS_DIR / "student_int8.onnx")
    transfer = []
    for eps in EPS:
        adv = x if eps == 0 else pgd(student, x, y, eps)
        transfer.append(float((run(sess, adv.numpy()).argmax(1) == y.numpy()).mean()))
    report["transfer_pgd_to_int8"] = transfer

    # подмена одного датчика: PGD с маской по каналу
    single = {}
    for s, sensor in enumerate(C.SENSORS):
        mask = torch.zeros(1, C.N_SENSORS, 1)
        mask[0, s, 0] = 1.0
        x0 = x.clone()
        adv = x0.clone()
        eps, steps = 0.5, 10
        for _ in range(steps):
            adv.requires_grad_(True)
            loss = torch.nn.functional.cross_entropy(student(adv), y)
            (grad,) = torch.autograd.grad(loss, adv)
            adv = adv.detach() + (2.5 * eps / steps) * grad.sign() * mask
            adv = torch.min(torch.max(adv, x0 - eps), x0 + eps)
        pred = predict_logits(student, adv).argmax(1)
        single[sensor] = {"accuracy": acc(pred, y), "masked": masked_rate(pred, y)}
    report["single_sensor_eps_0.5"] = single

    # автоэнкодер как детектор: доля состязательных окон выше порога аномальности
    ae = ConvAutoencoder()
    ae.load_state_dict(torch.load(C.MODELS_DIR / "autoencoder.pt"))
    threshold = json.loads((C.MODELS_DIR / "meta.json").read_text(encoding="utf-8"))["anomaly_threshold"]
    normal = y == 0
    detect = []
    for eps in EPS:
        adv = x[normal] if eps == 0 else pgd(student, x[normal], y[normal], eps)
        detect.append(float((reconstruction_error(ae, adv).mean(axis=1) > threshold).mean()))
    report["autoencoder_flags_adversarial_normal"] = detect

    (C.REPORTS_DIR / "adversarial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key in ("student", "robust"):
        print(f"  {key:8s} FGSM: " + " ".join(f"{v:.3f}" for v in report[key]["fgsm"]))
        print(f"  {key:8s} PGD : " + " ".join(f"{v:.3f}" for v in report[key]["pgd"]))
    print("  перенос на INT8:", " ".join(f"{v:.3f}" for v in transfer))
    print("  один датчик (eps=0.5):", {k: round(v["accuracy"], 3) for k, v in single.items()})
    print("  автоэнкодер помечает:", " ".join(f"{v:.3f}" for v in detect))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), constrained_layout=True)
    ax = axes[0]
    ax.plot(EPS, report["student"]["fgsm"], marker="o", color=BLUE, label="Обычная, FGSM")
    ax.plot(EPS, report["student"]["pgd"], marker="s", color=RED, label="Обычная, PGD-10")
    ax.plot(EPS, report["robust"]["fgsm"], marker="o", color=BLUE, ls="--", label="Сост. обучение, FGSM")
    ax.plot(EPS, report["robust"]["pgd"], marker="s", color=RED, ls="--", label="Сост. обучение, PGD-10")
    ax.plot(EPS, transfer, marker="^", color=GREY, ls=":", label="Перенос PGD на INT8")
    ax.set_xlabel("ε, доли σ датчика")
    ax.set_ylabel("Точность")
    ax.set_ylim(0, 1.02)
    ax.set_title("Точность под атакой")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.plot(EPS, report["student"]["pgd_masked"], marker="s", color=RED,
            label="Пропуск неисправности,\nобычная модель")
    ax.plot(EPS, report["robust"]["pgd_masked"], marker="s", color=GREEN,
            label="Пропуск неисправности,\nсост. обучение")
    ax.plot(EPS, detect, marker="D", color=ORANGE, ls="--", label="Автоэнкодер помечает\nатакованную норму")
    ax.set_xlabel("ε, доли σ датчика")
    ax.set_ylabel("Доля окон")
    ax.set_ylim(0, 1.02)
    ax.set_title("PGD: пропуск неисправности и детектор")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    names = [C.SENSOR_LABELS_RU[C.SENSORS.index(s)] for s in single]
    vals = [single[s]["accuracy"] for s in single]
    order = np.argsort(vals)
    ax.barh([names[i] for i in order], [vals[i] for i in order], color=BLUE)
    ax.axvline(report["student"]["pgd"][0], color=GREY, ls=":", label="Без атаки")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Точность")
    ax.set_title("Подмена одного датчика (ε = 0,5σ)")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7.5)
    save(fig, "adversarial")


if __name__ == "__main__":
    main()
