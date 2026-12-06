# Smart LLM Router

Лазарчик Михаил Павлович, ИТМО. Проект курса по дизайну ML-систем.

Маршрутизатор подбирает готовую языковую модель с учётом домена, языка и признаков сложности запроса. Задача — снизить полную стоимость обработки при сопоставимых качестве и задержке. В эксперименте сравниваются фиксированная модель, самый дешёвый допустимый вариант и автоматический выбор по профилям качества. Учитываются локальные вычисления, облачные платежи и расходы всех попыток.

## Домашнее задание №3

Обучили классификатор TF‑IDF с логистической регрессией, проверили Jev как вторую ступень и сравнили модели OpenCode Go для генерации Python и коротких литературных текстов на русском.

- [Основной отчёт и графики](reports/hw3/revision/README.md)
- [Повторный прогон с лимитом 4 096 токенов](reports/hw3/revision/limit-4096/README.md)
- [Этап 2. Подготовка прогнозных моделей](docs/ml_system_design_doc.md#этап-2-подготовка-прогнозных-моделей)
- [Раздел 3. Подготовка пилота](docs/ml_system_design_doc.md#3-подготовка-пилота)

### Воспроизведение ДЗ №3

Используйте Python 3.12. Выполняйте команды из корня репозитория в активном окружении `.venv`. Подготовка данных и проверка Python-кода выполняются на компьютере, генерация и решения Jev — через OpenCode Go.

```bash
python -m pip install -e ".[eda,hw3,dev]"
python scripts/fetch_data.py --hw3
python -m scripts.hw3_run prepare
```

Во втором блоке укажите путь к CLI с активным доступом к OpenCode. Если ключ уже задан в переменной окружения `OPENCODE_API_KEY`, аргументы `--opencode $cli` можно опустить.

```powershell
$cli = 'C:\путь\к\opencode-cli.exe'
python -m scripts.hw3_cascade validation --opencode $cli
python -m scripts.hw3_cascade test --opencode $cli
python -m scripts.hw3_cloud_python profile --opencode $cli
python -m scripts.hw3_cloud_python validation --opencode $cli
python -m scripts.hw3_cloud_python fit
python -m scripts.hw3_cloud_python test --opencode $cli
python -m scripts.hw3_cloud_python report
python -m scripts.hw3_cloud_literary --opencode $cli
```

Новые прогоны используют лимит 4 096 токенов. Повторный запуск продолжает сбор из кеша `data/raw/hw3`. Чтобы воспроизвести исходное облачное сравнение, добавьте `--max-output 384` к командам `hw3_cloud_python` и `hw3_cloud_literary`.

Для перестроения графиков по опубликованным данным запустите `python -m scripts.hw3_revision_plots`. Для проверки кода запустите `python -m unittest discover -s tests -v`. [Команды для отдельного эксперимента с Qwen3 и Ollama](reports/hw3/README.md#воспроизведение-локального-эксперимента)

## Домашнее задание №2

Выполнен EDA 2 464 заданий из MGSM, Belebele и HumanEval. Они образуют 902 группы связанных примеров. Обнаружены пробел по русскому Python, зависимость переводов и вопросов к общему тексту, повторяющиеся варианты в Belebele и изменённые условия исходного MGSM. Качество, скорость и расходы маршрутизатора будут измерены в экспериментах, описанных в дизайн-документе.

| Материал | Содержание |
| --- | --- |
| [Дизайн-документ](docs/ml_system_design_doc.md) | Данные, стратегии, проверка моделей, маршрутизация и пилот |
| [Отчёт EDA](reports/eda.md) | Шесть графиков, результаты проверок и решения по данным |
| [Сводка JSON](reports/eda_summary.json) и [таблицы](reports/tables) | Результаты расчётов и метаданные заданий |
| [Данные](data/README.md) и [закреплённые источники](data/sources.lock.json) | Условия использования, версии файлов и контрольные суммы |
| [Карта требований](docs/hw2_checklist.md) | Связь материалов с заданием курса |

## Воспроизведение

Запуск проверен на CPython 3.12 и 3.13. Для EDA достаточно CPU. Команды выполняются из корня репозитория.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[eda,dev]"
python scripts/fetch_data.py
python scripts/eda.py
python -m unittest discover -s tests -v
python -m ruff check .
python -m ruff format --check .
python -m pre_commit run --all-files
```

В Windows вместо `source` используется `.\.venv\Scripts\Activate.ps1`. При первой установке нужны доступ к пакетам и адресам из файла источников, словарь tiktoken и репозитории проверок pre-commit. Для повторного расчёта без сети храните `data/raw` и кеш tiktoken. Путь к словарю можно указать через `TIKTOKEN_CACHE_DIR` до первого запуска.

Скрипт загружает пять снимков заданий и список замен MGSM-Rev2. SHA-256 и размер сверяются перед записью и при чтении. EDA пишет результаты в `reports/` и выполняет только статические проверки заданий Python.

Материалы первого задания лежат в ветке [hw_1](https://github.com/Mixlazer/ML_Sys_Design_HW/tree/hw_1).
