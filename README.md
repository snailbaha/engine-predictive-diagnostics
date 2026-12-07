<h1 align="center">Предиктивная диагностика двигателя<br>по данным OBD-II/CAN на Edge-устройстве</h1>

<p align="center">
  <a href="https://github.com/snailbaha/engine-predictive-diagnostics/actions/workflows/ci.yml"><img src="https://github.com/snailbaha/engine-predictive-diagnostics/actions/workflows/ci.yml/badge.svg" alt="CI/CD"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-INT8-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime INT8">
  <img src="https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/Kubernetes-kind%20in%20CI-326CE5?logo=kubernetes&logoColor=white" alt="Kubernetes">
</p>

<p align="center">
  <b>20 КБ</b> модель · <b>0,04 мс</b> на окно на одном ядре CPU · <b>92,1 %</b> точность · в <b>12 раз</b> быстрее исходной модели PyTorch
</p>

![Веб-панель сервиса](docs/img/dashboard.png)

Проект по дисциплине «Инженерия компьютерных систем на основе искусственного интеллекта» (ТУИТ, 2026).

## Проблема

Штатная диагностика автомобиля работает по фиксированным порогам: индикатор Check Engine загорается, когда неисправность уже развилась. К этому моменту перегрев или масляное голодание уже могут повредить двигатель. При этом через разъём OBD-II непрерывно идёт телеметрия, по которой деградацию видно заранее — как нарушение связей между датчиками, а не выход одного из них за порог.

Отправлять телеметрию в облако плохо: связь в движении нестабильна, реакция нужна сразу, а данные раскрывают маршруты и стиль вождения. Поэтому модель должна работать на бортовом устройстве без GPU.

## Решение

Сервис принимает окно телеметрии (128 отсчётов × 8 датчиков, 10 Гц) и возвращает диагноз: исправен, один из четырёх типов неисправности или «неизвестная аномалия» — вместе с вкладом каждого датчика.

- **Классификатор** (1D-свёрточная сеть, 8 тыс. параметров, INT8) определяет перегрев, низкое давление масла, утечку во впуске и пропуски зажигания.
- **Автоэнкодер** обучен только на исправных окнах и ловит неисправности, которых не было в обучении.
- **Мониторинг** отдаёт метрики Prometheus и следит за дрейфом входных данных (PSI).

![Архитектура](reports/figures/arch_system.png)

## Документы

| Этап | Документ |
|---|---|
| 1. Предложение | [PDF](docs/01_Proposal.pdf) · [DOCX](docs/01_Proposal.docx) |
| 2. Обзор литературы | [PDF](docs/02_Literature_Review.pdf) · [DOCX](docs/02_Literature_Review.docx) |
| 3. Проектная документация | [PDF](docs/03_System_Design.pdf) · [DOCX](docs/03_System_Design.docx) |
| 6. Итоговый отчёт | [PDF](docs/04_Final_Report.pdf) · [DOCX](docs/04_Final_Report.docx) |
| 7. Презентация | [PDF](docs/05_Presentation.pdf) · [PPTX](docs/05_Presentation.pptx) |
| Демонстрация и защита | [сценарий демо](docs/DEMO.md) · [вопросы и ответы](docs/QA.md) |

## Результаты

| Вариант модели | Точность | Размер | p50, 1 ядро | Окон/с (пакет 128) |
|---|---|---|---|---|
| PyTorch FP32 (исходная) | 92,45 % | 475 КБ | 0,466 мс | 3 757 |
| ONNX FP32 | 92,45 % | 466 КБ | 0,139 мс | 7 658 |
| ONNX INT8 | 92,37 % | 132 КБ | 0,122 мс | 10 101 |
| Дистилляция + INT8 (развёрнута) | 92,12 % | 20 КБ | 0,038 мс | 97 174 |

Измерено на AMD Ryzen 5 5500U; бортовое устройство эмулируется привязкой процесса к одному ядру.
Данные синтетические (собственный симулятор), поэтому цифры точности относятся к симулятору, а не к реальному автомобилю.
Полные результаты — в `reports/*.json` и в [итоговом отчёте](docs/04_Final_Report.pdf).

| Оптимизация | Безопасность |
|---|---|
| ![Варианты модели](reports/figures/bench_edge.png) | ![Атаки](reports/figures/adversarial.png) |
| Переход на ONNX Runtime и уменьшение сети дали ускорение в 12 раз | Подмена показаний на 0,1σ роняет точность с 92 до 36 %; обучение на PGD-примерах поднимает её до 78 % |

| Справедливость | Roofline |
|---|---|
| ![Справедливость](reports/figures/fairness.png) | ![Roofline](reports/figures/roofline.png) |
| Для дизеля (15 % обучения) точность ниже на 2,7 п. п.; перевзвешивание сокращает разрыв до 1,7 | Модели ограничены вычислениями, а не памятью; малая сеть на одном окне берёт 16–19 % потолка ядра |

## Быстрый старт

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .

# сервис и веб-панель: http://localhost:8000 (описание API: /docs); в Windows то же делает run_demo.bat
.\.venv\Scripts\python.exe -m uvicorn engine_diag.api.app:app --port 8000

# тесты, включая порог качества модели
.\.venv\Scripts\python.exe -m pytest
```

Готовые модели ONNX лежат в `models/`, поэтому сервис запускается без обучения.

## Воспроизведение результатов

```powershell
.\.venv\Scripts\python.exe scripts\run_pipeline.py --stage all
```

| Шаг | Скрипт | Что делает |
|---|---|---|
| 1 | `01_make_data.py` | генерирует данные симулятором |
| 2 | `02_train.py` | обучает исходную сеть, дистиллированную, сеть с прунингом, автоэнкодер |
| 3 | `03_optimize.py` | экспорт в ONNX, квантование INT8, проверка точности |
| 4 | `04_benchmark.py` | задержка, пропускная способность, потоки, встроенный GPU, оценка энергии |
| 5 | `05_roofline.py` | анализ по модели Roofline |
| 6 | `06_adversarial.py` | атаки FGSM и PGD, подмена одного датчика, состязательное обучение |
| 7 | `07_explain.py` | интегрированные градиенты (Captum) и проверка окклюзией |
| 8 | `08_fairness.py` | метрики по типам двигателей, перевзвешивание |
| 9 | `09_drift_demo.py` | проверка мониторинга дрейфа (PSI) |
| 10 | `10_loadtest.py` | нагрузочный тест REST API |
| 11 | `11_figures.py`, `12_diagrams.py` | рисунки и схемы |

Полный прогон занимает около 20 минут на 6-ядерном CPU. Для замеров на встроенном GPU нужен пакет `onnxruntime-directml` (Windows).

## Docker и Kubernetes

```powershell
docker compose up --build          # сервис (1 CPU, 512 МБ) + Prometheus на :9090
kubectl apply -f deploy/k8s/       # Deployment, Service, HPA, PDB
```

Конвейер CI на каждый коммит поднимает кластер kind, применяет эти манифесты и проверяет сервис запросом через Service. Образ публикуется конвейером CI в `ghcr.io/snailbaha/engine-diag` при создании тега `v*`.

## API

| Метод и путь | Назначение |
|---|---|
| `POST /predict` | диагноз для одного окна 128 × 8 |
| `POST /predict/batch` | диагноз для пакета до 256 окон |
| `GET /health`, `GET /ready` | пробы для Kubernetes |
| `GET /metrics` | метрики Prometheus |
| `GET /drift` | PSI по датчикам |
| `GET /model` | версия модели и параметры |
| `GET /demo/step` | окно от симулятора и его диагноз (для панели) |

Пример запроса: `python scripts/client_example.py --fault misfire --severity 0.8`.

## Структура

```
src/engine_diag/      симулятор, модели, обучение, оптимизация, вывод, дрейф, API
scripts/              шаги конвейера и анализа
tests/                27 тестов: симулятор, дрейф, API, порог качества
models/               модели ONNX, нормализация, эталон дрейфа
reports/              результаты в JSON и рисунки
deploy/               манифесты Kubernetes, конфигурация Prometheus
docs/                 proposal, обзор литературы, проектная документация, отчёт, презентация
.github/workflows/    CI/CD
```

## Ключевые инженерные решения

- **1D-свёртки вместо LSTM**: фиксированный граф векторизуется и статически квантуется.
- **ONNX Runtime**: TensorRT требует GPU NVIDIA, OpenVINO ориентирован на Intel; нужен перенос x86 → ARM.
- **`reduce_range=True` при квантовании**: процессор без VNNI, иначе возможны переполнения.
- **Один поток на борту**: шесть потоков не ускоряют малую модель и тратят в 8 раз больше энергии.
- **Рабочий образ без PyTorch**: только numpy и ONNX Runtime, память сервиса 97 МБ.
- **Автоэнкодер как второй контур**: ловит неисправности, которых не было в обучении.

## Ограничения

- Данные синтетические; на реальном автомобиле модель нужно переобучить.
- Замеры «Edge» сделаны на одном ядре ноутбука, а не на плате ARM.
- Энергия оценена по процессорному времени, без ваттметра.
