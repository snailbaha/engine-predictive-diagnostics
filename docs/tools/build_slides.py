"""Сборка презентации: docs/05_Presentation.pptx и PDF-версия.

    python docs/tools/build_slides.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from slidekit import H, W, Para, Slide, preview, to_pptx  # noqa: E402, I001

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
IMG = ROOT / "docs" / "img"

# палитра: тёмный графит и янтарь, как на веб-панели
DARK, DARK2, DARK3 = "0B0F14", "121922", "1C2632"
AMBER, AMBER_SOFT = "D97706", "FEF3C7"
BG, CARD, LINE = "F4F5F7", "FFFFFF", "E1E5EA"
TEXT, MUTED, DIM, WHITE, PALE = "17202B", "5A6675", "9AA5B1", "FFFFFF", "C5CED8"
MX = 0.6          # поля слева и справа
CT, CB = 1.85, 6.85   # верх и низ области содержимого
CW = W - 2 * MX
GAP = 0.25


def base(section: str, title: str) -> Slide:
    """Светлый слайд: раздел над заголовком, заголовок, нижний колонтитул."""
    s = Slide(bg=BG)
    s.text(MX, 0.42, CW, 0.3, Para(section.upper(), size=11.5, bold=True, color=AMBER))
    s.text(MX, 0.74, CW, 0.95, Para(title, size=27, bold=True, color=TEXT), valign="top")
    s.text(MX, H - 0.4, 7.0, 0.25, Para("Предиктивная диагностика двигателя · Эрназаров Б. А.", size=10, color=DIM))
    s.text(W - MX - 1.0, H - 0.4, 1.0, 0.25, Para("0", size=10, color=DIM), align="right")
    s.number_item = len(s.items) - 1
    return s


def card(s: Slide, x: float, y: float, w: float, h: float, fill: str = CARD, line: str | None = LINE) -> None:
    s.rect(x, y, w, h, fill, radius=0.14, line=line)


def image_card(s: Slide, path: Path, x: float, y: float, w: float, h: float, pad: float = 0.15) -> None:
    card(s, x, y, w, h)
    s.image(path, x + pad, y + pad, w - 2 * pad, h - 2 * pad)


def bullets(items: list[str], size: float = 15, color: str = TEXT, space: float = 9) -> list[Para]:
    return [Para(t, size=size, color=color, bullet=True, space_after=space) for t in items]


def bullet_card(s: Slide, x: float, y: float, w: float, h: float, items: list[str], size: float = 15,
                head: str | None = None) -> None:
    card(s, x, y, w, h)
    top = y + 0.22
    if head:
        s.text(x + 0.28, top, w - 0.56, 0.35, Para(head, size=15, bold=True, color=AMBER))
        top += 0.48
    s.text(x + 0.28, top, w - 0.56, y + h - top - 0.15, bullets(items, size=size))


def stat(s: Slide, x: float, y: float, w: float, h: float, value: str, label: str, vsize: float = 30) -> None:
    card(s, x, y, w, h)
    s.text(x + 0.28, y + 0.16, w - 0.56, 0.62, Para(value, size=vsize, bold=True, color=AMBER), valign="middle")
    s.text(x + 0.28, y + 0.84, w - 0.56, h - 0.94, Para(label, size=12.5, color=MUTED))


def info_card(s: Slide, x: float, y: float, w: float, h: float, head: str, body: str, num: str | None = None,
              head_color: str = TEXT) -> None:
    card(s, x, y, w, h)
    tx = x + 0.28
    if num:
        s.rect(x + 0.25, y + 0.24, 0.46, 0.46, AMBER, radius=0.23)
        s.text(x + 0.25, y + 0.24, 0.46, 0.46, Para(num, size=15, bold=True, color=WHITE), align="center",
               valign="middle")
        tx = x + 0.88
    s.text(tx, y + 0.2, x + w - tx - 0.22, 0.55, Para(head, size=15, bold=True, color=head_color), valign="middle")
    s.text(x + 0.28, y + 0.86, w - 0.56, h - 0.96, Para(body, size=12.5, color=MUTED))


def takeaway(s: Slide, text: str, y: float = 6.2, h: float = 0.65) -> None:
    s.rect(MX, y, CW, h, DARK2, radius=0.12)
    s.text(MX + 0.3, y, 1.0, h, Para("ВЫВОД", size=11.5, bold=True, color="F59E0B"), valign="middle")
    s.text(MX + 1.3, y, CW - 1.6, h, Para(text, size=14, color=WHITE), valign="middle")


def cols(n: int, gap: float = GAP) -> tuple[float, list[float]]:
    w = (CW - gap * (n - 1)) / n
    return w, [MX + k * (w + gap) for k in range(n)]


def build() -> list[Slide]:
    slides: list[Slide] = []

    # ------------------------------------------------------------------ титул
    s = Slide(bg=DARK)
    s.rect(7.35, 1.55, 6.6, 3.35, DARK3, radius=0.16, line="2A3848")
    s.image(IMG / "dashboard.png", 7.5, 1.7, 6.3, 3.05)
    s.text(MX, 0.75, 6.4, 0.3, Para("EDGE AI · OBD-II / CAN", size=12, bold=True, color="F59E0B"))
    s.text(MX, 1.3, 6.5, 2.75, Para("Предиктивная диагностика двигателя автомобиля", size=40, bold=True, color=WHITE))
    s.text(MX, 4.05, 6.3, 0.95, Para("Модель на бортовом процессоре определяет неисправность по данным датчиков "
                                    "раньше, чем загорится Check Engine", size=16, color=PALE))
    w4 = 2.85
    for k, (value, label) in enumerate([("0,04 мс", "на окно, одно ядро CPU"), ("20 КБ", "размер модели"),
                                        ("92,1 %", "точность на тесте"), ("×12", "быстрее PyTorch")]):
        x = MX + k * (w4 + 0.24)
        s.rect(x, 5.3, w4, 1.05, DARK2, radius=0.12, line="263342")
        s.text(x + 0.22, 5.36, w4 - 0.44, 0.52, Para(value, size=24, bold=True, color="F59E0B"), valign="middle")
        s.text(x + 0.22, 5.9, w4 - 0.44, 0.35, Para(label, size=12, color=PALE))
    s.text(MX, 6.72, 12.0, 0.3, Para("Эрназаров Бахром Азизович · магистрант 1 курса, группа 203-26 KIr · "
                                    "ТУИТ имени Мухаммада аль-Хорезми · 2026", size=12, color=DIM))
    s.notes = ("Здравствуйте. Тема проекта — предиктивная диагностика двигателя по данным OBD-II. "
               "Покажу проблему, архитектуру, результаты оптимизации, анализ безопасности и живую демонстрацию.")
    slides.append(s)

    # ---------------------------------------------------------------- проблема
    s = base("Проблема", "Штатная диагностика замечает неисправность слишком поздно")
    w4, xs = cols(4)
    s.rect(xs[0], CT, 2 * w4 + GAP, 0.38, AMBER, radius=0.1)
    s.text(xs[0], CT, 2 * w4 + GAP, 0.38, Para("ЗДЕСЬ ДОЛЖНА СРАБОТАТЬ ПРЕДИКТИВНАЯ ДИАГНОСТИКА", size=11.5, bold=True,
                                               color=WHITE), align="center", valign="middle")
    s.rect(xs[2], CT, w4, 0.38, DIM, radius=0.1)
    s.text(xs[2], CT, w4, 0.38, Para("ШТАТНАЯ ДИАГНОСТИКА", size=11.5, bold=True, color=WHITE), align="center",
           valign="middle")
    stages = [
        ("1", "Зарождение", "Связи между датчиками начинают нарушаться. Пороги не превышены"),
        ("2", "Развитие", "Отклонение растёт. Водитель ничего не замечает"),
        ("3", "Check Engine", "Порог превышен. Штатная диагностика срабатывает только здесь"),
        ("4", "Поломка", "Перегрев или масляное голодание могут вывести двигатель из строя"),
    ]
    for x, (num, head, body) in zip(xs, stages, strict=True):
        info_card(s, x, CT + 0.52, w4, 1.75, head, body, num=num)
    s.text(MX, 4.3, CW, 0.38, Para("Почему задача трудная", size=17, bold=True, color=TEXT))
    w3, xs3 = cols(3)
    why = [
        ("Норма зависит от режима",
         "Давление масла 1,5 бар нормально на холостом ходу и опасно на 4000 об/мин. Порог этого не различает"),
        ("Облако не подходит",
         "Связь в движении нестабильна, реакция нужна сразу, а телеметрия раскрывает маршруты водителя"),
        ("Бортовой компьютер слаб",
         "Нет GPU, одно ядро процессора и сотни мегабайт памяти. Модель должна быть очень малой"),
    ]
    for x, (head, body) in zip(xs3, why, strict=True):
        info_card(s, x, 4.8, w3, CB - 4.8, head, body, head_color=AMBER)
    s.notes = ("Начну с проблемы. Неисправность двигателя развивается постепенно, но штатная диагностика работает "
               "по порогам и срабатывает на третьей стадии, когда повреждение уже возможно. Телеметрия при этом "
               "идёт непрерывно, и по ней отклонение видно раньше. Трудностей три: норма зависит от режима "
               "работы, облако использовать нельзя, а бортовой компьютер слабый.")
    slides.append(s)

    # -------------------------------------------------------------------- цель
    s = base("Цель", "Диагностика на борту, заранее и с объяснением решения")
    goals = [
        ("1", "Определить тип неисправности", "Модель на бортовом CPU ставит диагноз по окну телеметрии: 8 датчиков, 12,8 с"),
        ("2", "Поймать неизвестное", "Второй контур — автоэнкодер — замечает неисправности, которых не было в обучении"),
        ("3", "Объяснить решение", "Сервис показывает, какой датчик выбивается из нормы"),
        ("4", "Пройти полный цикл", "Docker, Kubernetes, CI/CD, мониторинг дрейфа, анализ безопасности и справедливости"),
    ]
    gh = (CB - CT - 3 * 0.18) / 4
    for k, (num, head, body) in enumerate(goals):
        y = CT + k * (gh + 0.18)
        card(s, MX, y, 6.9, gh)
        s.rect(MX + 0.25, y + (gh - 0.5) / 2, 0.5, 0.5, AMBER, radius=0.25)
        s.text(MX + 0.25, y + (gh - 0.5) / 2, 0.5, 0.5, Para(num, size=16, bold=True, color=WHITE), align="center",
               valign="middle")
        s.text(MX + 1.0, y + 0.12, 5.7, 0.38, Para(head, size=15.5, bold=True, color=TEXT), valign="middle")
        s.text(MX + 1.0, y + 0.5, 5.7, gh - 0.58, Para(body, size=12.5, color=MUTED))
    rx, rw = MX + 6.9 + GAP, (CW - 6.9 - 2 * GAP) / 2
    rh = (CB - CT - GAP) / 2
    stat(s, rx, CT, rw, rh, "0,04 мс", "на одно окно телеметрии, одно ядро CPU", vsize=34)
    stat(s, rx + rw + GAP, CT, rw, rh, "20 КБ", "размер развёрнутой модели", vsize=34)
    stat(s, rx, CT + rh + GAP, rw, rh, "92,1 %", "точность на тесте", vsize=34)
    stat(s, rx + rw + GAP, CT + rh + GAP, rw, rh, "×12", "быстрее исходной модели PyTorch при потере 0,3 п. п.",
         vsize=34)
    s.notes = ("Отсюда цель: модель прямо на бортовом устройстве, которая называет тип неисправности и объясняет "
               "решение. Справа итоговые цифры, к которым я приду в докладе.")
    slides.append(s)

    # ------------------------------------------------------------- архитектура
    s = base("Архитектура", "Три контура: вывод на борту, конвейер MLOps и мониторинг")
    image_card(s, FIG / "arch_system.png", MX, CT, 8.5, CB - CT)
    ax, aw = MX + 8.5 + GAP, CW - 8.5 - GAP
    notes4 = [
        ("Две модели", "Классификатор и автоэнкодер для неизвестных аномалий"),
        ("Co-design", "CPU без ускорителя → 1D-свёртки, INT8, один поток"),
        ("ONNX Runtime", "Один артефакт для x86 и ARM"),
        ("Обратная связь", "Дрейф данных запускает переобучение"),
    ]
    ah = (CB - CT - 3 * 0.16) / 4
    for k, (head, body) in enumerate(notes4):
        y = CT + k * (ah + 0.16)
        card(s, ax, y, aw, ah)
        s.text(ax + 0.24, y + 0.12, aw - 0.48, 0.34, Para(head, size=14, bold=True, color=AMBER), valign="middle")
        s.text(ax + 0.24, y + 0.48, aw - 0.48, ah - 0.55, Para(body, size=12.5, color=TEXT))
    s.notes = ("Контур вывода не зависит от сети. Классификатор знает четыре неисправности, автоэнкодер ловит "
               "остальное. Выбор свёрток, INT8 и ONNX Runtime продиктован аппаратурой: бортовой CPU без GPU.")
    slides.append(s)

    # ------------------------------------------------------------------ данные
    s = base("Данные", "8 датчиков двигателя, окно 12,8 секунды")
    sensors = [
        ("Обороты", "об/мин", "пропуски зажигания"),
        ("Нагрузка", "%", "пропуски зажигания"),
        ("Дроссель", "%", "задаёт режим работы"),
        ("Температура", "°C", "перегрев"),
        ("Давление масла", "бар", "низкое давление масла"),
        ("Давление впуска", "кПа", "утечка во впуске"),
        ("Расход воздуха", "г/с", "утечка во впуске, дизель"),
        ("Топл. коррекция", "%", "утечка, пропуски зажигания"),
    ]
    w4, xs = cols(4)
    for k, (name, unit, reacts) in enumerate(sensors):
        x, y = xs[k % 4], CT + (k // 4) * 1.6
        card(s, x, y, w4, 1.4)
        s.text(x + 0.24, y + 0.13, w4 - 1.15, 0.36, Para(name, size=14, bold=True, color=TEXT), valign="middle")
        s.rect(x + w4 - 0.98, y + 0.16, 0.76, 0.3, AMBER_SOFT, radius=0.15)
        s.text(x + w4 - 0.98, y + 0.16, 0.76, 0.3, Para(unit, size=11, bold=True, color=AMBER), align="center",
               valign="middle")
        s.text(x + 0.24, y + 0.68, w4 - 0.48, 0.2, Para("РЕАГИРУЕТ НА", size=9, bold=True, color=DIM))
        s.text(x + 0.24, y + 0.92, w4 - 0.48, 0.36, Para(reacts, size=13, color=MUTED))
    w3, xs3 = cols(3)
    sy = CT + 2 * 1.6 + 0.05
    stat(s, xs3[0], sy, w3, CB - sy, "128 × 8", "отсчётов в окне: 10 измерений в секунду, 12,8 с работы двигателя")
    stat(s, xs3[1], sy, w3, CB - sy, "48 000", "окон: 30 000 обучение, 6 000 валидация, 12 000 тест")
    stat(s, xs3[2], sy, w3, CB - sy, "3 × 3 × 5", "типа двигателей, режима езды и состояний: норма и 4 неисправности")
    s.notes = ("Модель получает то, что отдаёт разъём OBD-II: восемь датчиков, десять измерений в секунду. "
               "Одно окно — 128 отсчётов, почти 13 секунд работы двигателя. Под каждым датчиком указано, "
               "на какую неисправность он реагирует. Давления масла в стандартных параметрах OBD-II обычно нет, "
               "оно берётся из CAN-шины производителя.")
    slides.append(s)

    s = base("Данные", "Источник — симулятор двигателя, а не реальный автомобиль")
    image_card(s, FIG / "signals.png", MX, CT, CW, 2.6)
    w2, xs2 = cols(2)
    bullet_card(s, xs2[0], 4.62, w2, 1.45, [
        "Открытых размеченных данных об отказах автомобильных двигателей нет",
        "Симулятор сохраняет связи: обороты → давление масла, дроссель → впуск",
    ], size=12.5)
    bullet_card(s, xs2[1], 4.62, w2, 1.45, [
        "Выраженность от 0,05 до 1: ранние стадии почти не отличимы от нормы",
        "Дизель — 15 % обучения: намеренно, для проверки справедливости",
    ], size=12.5)
    takeaway(s, "Точность 92 % получена на симуляторе. На реальном автомобиле модель нужно переобучить", y=6.22,
             h=0.63)
    s.notes = ("Данные синтетические — это главное ограничение проекта, говорю об этом прямо. "
               "Неисправность вносится как нарушение связей между датчиками, а не как выход одного датчика за порог. "
               "Сравнения до и после оптимизации и выводы об устойчивости от этого не страдают.")
    slides.append(s)

    # ------------------------------------------------------------- оптимизация
    s = base("Оптимизация", "Главный выигрыш дали среда исполнения и размер сети")
    image_card(s, FIG / "bench_edge.png", MX, CT, 8.3, 3.55)
    bullet_card(s, MX + 8.3 + GAP, CT, CW - 8.3 - GAP, 3.55, [
        "PyTorch → ONNX Runtime: в 3,4 раза быстрее, точность та же",
        "INT8: −0,07 п. п. точности, вдвое больше окон в секунду на пакете",
        "Прунинг 60 % вывод не ускорил",
        "Дистилляция не помогла: малая сеть без учителя не хуже",
    ], size=13)
    w3, xs3 = cols(3)
    sy = CT + 3.55 + GAP
    stat(s, xs3[0], sy, w3, CB - sy, "×12", "задержка: 0,466 → 0,038 мс")
    stat(s, xs3[1], sy, w3, CB - sy, "×23", "размер: 466 → 20 КБ")
    stat(s, xs3[2], sy, w3, CB - sy, "×12", "энергия: 1,24 → 0,10 мДж (оценка)")
    s.notes = ("Сравнил шесть вариантов на одном ядре. Два результата отрицательные, и они тоже важны: "
               "прунинг не ускоряет плотные свёртки, а дистилляция здесь не дала прироста.")
    slides.append(s)

    # --------------------------------------------------------------- платформы
    s = base("Платформы", "Для малой модели одно ядро CPU лучше шести ядер и GPU")
    image_card(s, FIG / "roofline.png", MX, CT, 6.5, 4.15)
    bullet_card(s, MX + 6.5 + GAP, CT, CW - 6.5 - GAP, 4.15, [
        "Roofline: потолок ядра 106 GFLOP/с, память 24,6 ГБ/с",
        "Модели ограничены вычислениями, а не памятью",
        "Малая сеть на одном окне берёт лишь 16–19 % потолка: время уходит на накладные расходы",
        "6 потоков: ускорение 1,0–1,2 и в 8 раз больше энергии",
        "Встроенный GPU на одном окне в 10 раз медленнее CPU",
    ], size=14)
    takeaway(s, "API целиком: 223 запроса/с, p99 = 5,4 мс, память 97 МБ. Более 90 % времени — HTTP и JSON, а не модель",
             y=6.2, h=0.65)
    s.notes = ("Сравнил три платформы: одно ядро, шесть ядер и встроенный GPU через DirectML. "
               "Вывод подтверждает выбор CPU. Узкое место сервиса — сериализация, а не модель.")
    slides.append(s)

    # ----------------------------------------------------------- развёртывание
    s = base("Развёртывание", "Один образ для борта и для кластера Kubernetes")
    image_card(s, FIG / "arch_k8s.png", MX, CT, 7.9, 2.6)
    bullet_card(s, MX + 7.9 + GAP, CT, CW - 7.9 - GAP, 2.6, [
        "Образ без PyTorch, непривилегированный пользователь",
        "Лимиты: 1 CPU, 512 МБ",
        "Автомасштабирование: от 2 до 8 подов",
    ], size=13.5)
    w3, xs3 = cols(3)
    dy = CT + 2.6 + GAP
    deploy = [
        ("CI/CD", "GitHub Actions: линтер, 27 тестов, сборка образа, развёртывание в кластере kind"),
        ("Порог качества", "Точность ниже 90 % или расхождение INT8 и FP32 блокируют сборку"),
        ("Мониторинг", "Prometheus: задержка, классы, память; PSI-дрейф по каждому датчику, оповещения"),
    ]
    for k, (x, (head, body)) in enumerate(zip(xs3, deploy, strict=True)):
        info_card(s, x, dy, w3, CB - dy, head, body, num=str(k + 1))
    s.notes = ("Сервис без состояния, поэтому масштабируется репликами. Конвейер CI блокирует сборку, "
               "если модель не проходит порог качества, а затем выкатывает сервис в кластер kind и проверяет "
               "его запросом.")
    slides.append(s)

    # ------------------------------------------------------------ безопасность
    s = base("Безопасность", "Подмена показаний на 0,1σ роняет точность с 92 до 36 %")
    image_card(s, FIG / "adversarial.png", MX, CT, CW, 3.3)
    w3, xs3 = cols(3)
    by = CT + 3.3 + GAP
    sec = [
        ("Квантование не защищает", "Атака с FP32 полностью переносится на INT8: 35,9 %"),
        ("Достаточно одного датчика", "Подмена топливной коррекции на 0,5σ: точность 30 %"),
        ("Защита работает частично", "Обучение на PGD: 78 % под атакой, −4,2 п. п. на чистых данных"),
    ]
    for x, (head, body) in zip(xs3, sec, strict=True):
        info_card(s, x, by, w3, CB - by, head, body, head_color=AMBER)
    s.notes = ("Угроза практическая: в CAN-шину можно внедрить сообщения. Сигма — стандартное отклонение датчика, "
               "0,1 сигмы для температуры — около двух градусов. Автоэнкодер замечает только грубые атаки.")
    slides.append(s)

    # ------------------------------------------------------------ объяснимость
    s = base("Объяснимость", "Модель смотрит на те датчики, которые ломает неисправность")
    image_card(s, FIG / "xai_heatmap.png", MX, CT, CW, 3.6)
    w2, xs2 = cols(2)
    xy = CT + 3.6 + GAP
    bullet_card(s, xs2[0], xy, w2, CB - xy, [
        "Интегрированные градиенты (Captum): главный датчик верен для всех 4 неисправностей",
        "Перегрев → температура, масло → давление масла",
    ], size=12.5)
    bullet_card(s, xs2[1], xy, w2, CB - xy, [
        "Проверка окклюзией: согласие 0,88 и 0,81 для перегрева и масла",
        "Для утечки и пропусков согласие слабее: 0,33",
    ], size=12.5)
    s.notes = ("Объяснения проверены двумя независимыми методами. Там, где признак неисправности распределён "
               "по нескольким датчикам, методы согласуются хуже — это честное ограничение.")
    slides.append(s)

    # ---------------------------------------------- справедливость и надёжность
    s = base("Справедливость и надёжность", "Для дизеля качество ниже, перевзвешивание сокращает разрыв")
    image_card(s, FIG / "fairness.png", MX, CT, 8.3, 3.05)
    bullet_card(s, MX + 8.3 + GAP, CT, CW - 8.3 - GAP, 3.05, [
        "Разрыв точности: 2,7 → 1,7 п. п.",
        "Разрыв TPR: 4,0 → 2,6 п. п.",
        "Общая точность не упала: 92,2 → 92,6 %",
    ], size=14)
    w3, xs3 = cols(3)
    fy = CT + 3.05 + GAP
    stat(s, xs3[0], fy, w3, CB - fy, "85 %", "неизвестной неисправности ловит автоэнкодер; классификатор называет "
                                            "её нормой")
    stat(s, xs3[1], fy, w3, CB - fy, "0,05 → 0,96", "PSI при смещении датчика на 6 °C: мониторинг сработал")
    stat(s, xs3[2], fy, w3, CB - fy, "56 %", "ранних неисправностей найдено; при выраженности выше 0,4 — 97 %")
    s.notes = ("Людей в данных нет, поэтому группы — типы двигателей. Внизу три результата по надёжности: "
               "автоэнкодер, мониторинг дрейфа и предел раннего обнаружения.")
    slides.append(s)

    # ------------------------------------------------------------------- демо
    s = Slide(bg=DARK)
    s.text(MX, 0.5, 8.0, 0.3, Para("ЖИВАЯ ДЕМОНСТРАЦИЯ", size=12, bold=True, color="F59E0B"))
    s.text(MX, 0.85, 12.0, 0.7, Para("Сервис и панель: http://localhost:8000", size=30, bold=True, color=WHITE),
           valign="middle")
    iw = 8.6
    ih = iw * 900 / 1920
    s.rect(MX, 1.75, iw + 0.2, ih + 0.2, DARK3, radius=0.14, line="2A3848")
    s.image(IMG / "dashboard.png", MX + 0.1, 1.85, iw, ih)
    steps = [
        ("1", "Норма", "диагноз и задержка в реальном времени"),
        ("2", "Перегрев", "диагноз меняется, подсвечен датчик температуры"),
        ("3", "Неизвестное", "классификатор молчит, автоэнкодер поднимает тревогу"),
        ("4", "Метрики", "/metrics для Prometheus, PSI на панели"),
    ]
    sx, sw = MX + iw + 0.2 + GAP, CW - iw - 0.2 - GAP
    sh = (ih + 0.2 - 3 * 0.14) / 4
    for k, (num, head, body) in enumerate(steps):
        y = 1.75 + k * (sh + 0.14)
        s.rect(sx, y, sw, sh, DARK2, radius=0.12, line="263342")
        s.rect(sx + 0.2, y + (sh - 0.44) / 2, 0.44, 0.44, AMBER, radius=0.22)
        s.text(sx + 0.2, y + (sh - 0.44) / 2, 0.44, 0.44, Para(num, size=14, bold=True, color=WHITE), align="center",
               valign="middle")
        s.text(sx + 0.8, y + 0.12, sw - 0.95, 0.36, Para(head, size=14, bold=True, color=WHITE), valign="middle")
        s.text(sx + 0.8, y + 0.5, sw - 0.95, sh - 0.55, Para(body, size=11.5, color=PALE))
    s.text(MX, 6.35, CW, 0.6, Para("Запуск: двойной щелчок по run_demo.bat. Все сценарии переключаются кнопками на панели",
                                   size=13, color=DIM), valign="middle")
    s.notes = "Переключаюсь на браузер и показываю четыре шага."
    slides.append(s)

    # ------------------------------------------------------------------ итоги
    s = Slide(bg=DARK)
    s.text(MX, 0.5, 8.0, 0.3, Para("ИТОГИ", size=12, bold=True, color="F59E0B"))
    s.text(MX, 0.85, 12.0, 0.7, Para("Выводы и дальнейшая работа", size=30, bold=True, color=WHITE), valign="middle")
    w2, xs2 = cols(2)
    blocks = [
        ("Что получено", [
            "Сервис диагностики: 20 КБ, 0,04 мс, 92,1 %",
            "Для малой модели важны среда исполнения и архитектура, а не потоки и GPU",
            "Квантование не влияет на устойчивость к атакам",
            "Автоэнкодер необходим как второй контур",
        ]),
        ("Ограничения и планы", [
            "Данные синтетические → записи с реального автомобиля",
            "Edge эмулирован одним ядром → замеры на Raspberry Pi или Jetson",
            "JSON занимает 90 % времени запроса → gRPC",
            "Выпустить перевзвешенную и устойчивую к атакам модель",
        ]),
    ]
    for x, (head, items) in zip(xs2, blocks, strict=True):
        s.rect(x, 1.85, w2, 3.95, DARK2, radius=0.14, line="263342")
        s.text(x + 0.32, 2.05, w2 - 0.64, 0.4, Para(head, size=18, bold=True, color="F59E0B"))
        s.text(x + 0.32, 2.7, w2 - 0.64, 3.0, bullets(items, size=16, color=WHITE, space=13))
    s.text(MX, 6.3, CW, 0.6, Para("Спасибо за внимание!  Код и документы: github.com/snailbaha/engine-predictive-diagnostics",
                                  size=15, color=PALE), valign="middle")
    s.notes = "Спасибо за внимание. Готов ответить на вопросы."
    slides.append(s)

    for number, slide in enumerate(slides, 1):
        idx = getattr(slide, "number_item", None)
        if idx is not None:
            slide.items[idx][5][0].text = str(number)
    return slides


def main() -> None:
    slides = build()
    out = ROOT / "docs" / "05_Presentation.pptx"
    to_pptx(slides, out)
    n = preview(slides, ROOT / "docs" / "05_Presentation.pdf", ROOT / "docs" / "_preview" / "slides")
    print(f"{out.name}: {n} слайдов")


if __name__ == "__main__":
    main()
