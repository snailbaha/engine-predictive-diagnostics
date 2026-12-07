"""Архитектурные схемы для проектной документации (рисуются matplotlib, без внешних редакторов)."""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from engine_diag.plotting import plt, save, setup

C_EDGE, C_CLOUD, C_MON, C_VEH, C_BOX = "#E8F1FA", "#FDF1DC", "#E6F4EC", "#F1F1F1", "#FFFFFF"
EDGE = "#3B4A5A"


def box(ax, x, y, w, h, text, fc=C_BOX, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=EDGE, lw=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=3, linespacing=1.25)


def group(ax, x, y, w, h, title, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=fc, ec=EDGE, lw=1.2, ls="--", zorder=1))
    ax.text(x + 0.15, y + h - 0.12, title, ha="left", va="top", fontsize=9, fontweight="bold", zorder=3)


def arrow(ax, p0, p1, text=None, rad=0.0, color=EDGE, ls="-", fs=7.5, dy=0.12):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=4))
    if text:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, text, ha="center", va="bottom",
                fontsize=fs, color=color, zorder=5)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def architecture():
    fig, ax = canvas(11.0, 6.2)
    fb = "#B5521B"
    # --- верхний ряд: поток данных слева направо --------------------------------
    group(ax, 0.15, 3.75, 2.05, 2.3, "Автомобиль", C_VEH)
    box(ax, 0.3, 4.85, 1.75, 0.65, "Датчики двигателя\n(ЭБУ)", fs=8)
    box(ax, 0.3, 3.95, 1.75, 0.65, "Шина CAN /\nадаптер OBD-II", fs=8)
    arrow(ax, (1.175, 4.85), (1.175, 4.6))

    group(ax, 2.45, 3.75, 6.5, 2.3, "Бортовое Edge-устройство: контейнер, 1 ядро CPU, 512 МБ", C_EDGE)
    ex, ew, eg = 2.62, 1.4, 0.2
    xs = [ex + i * (ew + eg) for i in range(4)]
    box(ax, xs[0], 4.4, ew, 0.75, "REST API\nPOST /predict", fs=8)
    box(ax, xs[1], 4.4, ew, 0.75, "Проверка входа,\nнормализация", fs=8)
    box(ax, xs[2], 4.85, ew, 0.6, "Классификатор\n1D-CNN INT8", fc="#D5E6F7", fs=8, bold=True)
    box(ax, xs[2], 4.1, ew, 0.6, "Автоэнкодер\nFP32", fc="#D5E6F7", fs=8, bold=True)
    box(ax, xs[3], 4.4, ew, 0.75, "Логика решения:\nдиагноз, аномалия", fs=7.5)
    ax.text(xs[2] + ew / 2, 3.92, "ONNX Runtime", ha="center", fontsize=7.5, color=EDGE, style="italic")
    arrow(ax, (2.05, 4.275), (xs[0], 4.775), text=None)
    ax.text(2.33, 4.02, "окно\n128×8", ha="center", fontsize=7, color=EDGE)
    arrow(ax, (xs[0] + ew, 4.775), (xs[1], 4.775))
    arrow(ax, (xs[1] + ew, 4.85), (xs[2], 5.15))
    arrow(ax, (xs[1] + ew, 4.7), (xs[2], 4.4))
    arrow(ax, (xs[2] + ew, 5.15), (xs[3], 4.85))
    arrow(ax, (xs[2] + ew, 4.4), (xs[3], 4.7))

    box(ax, 9.2, 4.4, 1.65, 0.75, "Панель водителя,\nсервисный центр", fc=C_VEH, fs=8)
    arrow(ax, (xs[3] + ew, 4.775), (9.2, 4.775))
    ax.text(10.02, 4.02, "диагноз и\nвклад датчиков", ha="center", fontsize=7, color=EDGE)

    # --- нижний ряд: MLOps и мониторинг -----------------------------------------
    group(ax, 0.15, 0.25, 6.15, 2.85, "Конвейер MLOps: рабочая станция и GitHub Actions", C_CLOUD)
    mw, mg = 1.05, 0.14
    mx = [0.3 + i * (mw + mg) for i in range(5)]
    labels = ["Данные\n(симулятор)", "Обучение\n(PyTorch)", "ONNX, INT8,\nдистилляция",
              "Тесты и порог\nкачества", "Docker-образ,\nреестр"]
    for x, label in zip(mx, labels, strict=True):
        box(ax, x, 1.45, mw, 0.8, label, fs=7.6)
    for i in range(4):
        arrow(ax, (mx[i] + mw, 1.85), (mx[i + 1], 1.85))
    arrow(ax, (mx[4] + mw / 2, 2.25), (mx[4] + mw / 2, 3.75))
    ax.text(mx[4] + mw / 2 - 0.1, 3.3, "развёртывание\nобраза", ha="right", fontsize=7.5, color=EDGE)

    group(ax, 6.6, 0.25, 4.25, 2.85, "Мониторинг", C_MON)
    box(ax, 6.75, 1.65, 1.9, 0.75, "Prometheus: задержка,\nCPU, память", fs=7.8)
    box(ax, 8.8, 1.65, 1.9, 0.75, "Дрейф данных (PSI),\nдоля аномалий", fs=7.8)
    box(ax, 7.65, 0.45, 2.2, 0.7, "Правила оповещений", fs=8)
    arrow(ax, (8.25, 3.75), (8.25, 2.4))
    ax.text(8.35, 3.3, "GET /metrics", ha="left", fontsize=7.5, color=EDGE)
    arrow(ax, (7.7, 1.65), (8.3, 1.15))
    arrow(ax, (9.75, 1.65), (9.2, 1.15))

    # обратная связь: оповещение о дрейфе запускает переобучение
    ax.plot([7.65, mx[0] + mw / 2], [0.8, 0.8], color=fb, ls="--", lw=1.1, zorder=4)
    arrow(ax, (mx[0] + mw / 2, 0.8), (mx[0] + mw / 2, 1.45), color=fb, ls="--")
    ax.text(3.6, 0.88, "дрейф или падение качества → переобучение", ha="center", fontsize=7.8, color=fb)
    save(fig, "arch_system")


def pipeline():
    fig, ax = canvas(11.0, 3.1)
    stages = [
        ("1. Данные", "симулятор OBD-II\n30 000 окон\nнормализация", C_VEH),
        ("2. Модель", "1D-CNN + автоэнкодер\nдистилляция\nINT8 (ONNX Runtime)", C_EDGE),
        ("3. API", "FastAPI: /predict\nпроверка входа\nDocker, Kubernetes", C_EDGE),
        ("4. Мониторинг", "Prometheus\nPSI-дрейф\nоповещения", C_MON),
        ("5. Справедливость", "метрики по группам\nатаки FGSM/PGD\nобъяснения (IG)", C_CLOUD),
    ]
    w, gap, x0 = 1.9, 0.3, 0.15
    for i, (title, body, fc) in enumerate(stages):
        x = x0 + i * (w + gap)
        box(ax, x, 1.0, w, 1.6, "", fc=fc)
        ax.text(x + w / 2, 2.38, title, ha="center", va="center", fontsize=9, fontweight="bold", zorder=3)
        ax.text(x + w / 2, 1.62, body, ha="center", va="center", fontsize=8.2, zorder=3, linespacing=1.35)
        if i:
            arrow(ax, (x - gap, 1.8), (x, 1.8))
    last = x0 + 3 * (w + gap) + w / 2
    arrow(ax, (last, 1.0), (x0 + w / 2, 1.0), rad=-0.14, color="#B5521B", ls="--")
    ax.text(5.5, 0.12, "обратная связь: дрейф данных или падение качества → переобучение",
            ha="center", fontsize=8.5, color="#B5521B")
    save(fig, "arch_pipeline")


def kubernetes():
    fig, ax = canvas(11.0, 3.6)
    group(ax, 2.5, 0.3, 6.1, 3.1, "Кластер Kubernetes, namespace engine-diag", C_EDGE)
    box(ax, 0.2, 1.5, 1.7, 0.8, "Клиенты\n(шлюз автопарка)", fc=C_VEH)
    box(ax, 2.8, 1.5, 1.5, 0.8, "Service\nClusterIP :80")
    for k, y in enumerate((2.35, 1.5, 0.65)):
        label = "Pod: API + модель\n1 CPU, 512 МБ" if k < 2 else "… до 8 подов"
        box(ax, 4.9, y, 1.9, 0.62, label, fc="#D5E6F7" if k < 2 else C_BOX, fs=8)
        arrow(ax, (4.3, 1.9), (4.9, y + 0.31))
    box(ax, 7.1, 2.2, 1.35, 0.8, "HPA\nCPU > 70 %", fc=C_CLOUD)
    box(ax, 7.1, 0.75, 1.35, 0.8, "PDB\nmin 1 под", fc=C_CLOUD)
    arrow(ax, (7.1, 2.6), (6.8, 2.66))
    arrow(ax, (7.1, 1.15), (6.8, 1.0))
    box(ax, 9.0, 1.5, 1.8, 0.8, "Prometheus\nопрос /metrics", fc=C_MON)
    arrow(ax, (9.0, 1.9), (6.8, 1.81), ls="--", color="#2E7D4F")
    arrow(ax, (1.9, 1.9), (2.8, 1.9))
    ax.text(5.85, 0.42, "Deployment: RollingUpdate, пробы /ready и /health",
            ha="center", fontsize=7.8, color=EDGE)
    save(fig, "arch_k8s")


def main():
    setup()
    architecture()
    pipeline()
    kubernetes()
    print("схемы сохранены")


if __name__ == "__main__":
    main()
