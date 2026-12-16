# Smart LLM Router

Лазарчик Михаил Павлович, ИТМО. Проект курса по дизайну ML-систем.

Маршрутизатор определяет тип задания и выбирает модель из подписки OpenCode Go с учётом качества, цены и времени ответа. В рабочей версии доступны генерация Python и создание коротких художественных текстов на русском языке.

## Домашнее задание №4

[Архитектура и измерения](docs/ml_system_design_doc.md#4-внедрение) · [Сервис](scripts/hw4_service.py) · [Нагрузка на /predict](reports/hw4/load.png) · [Нагрузка через Go](reports/hw4/route.md) · [Проверка каскада](reports/hw4/replay.csv)

### Запуск через OpenCode Go

Выполняйте команды из корня репозитория на Python 3.12. Нужна активная подписка Go. Подойдут CLI OpenCode с действующей авторизацией либо переменная окружения `OPENCODE_API_KEY`. Для CLI используйте тот же способ входа, что и в ДЗ №3. Пример для PowerShell на Windows.

```powershell
python -m pip install -e ".[eda,hw3,dev]"
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
$cli = Join-Path $env:LOCALAPPDATA 'Programs\@opencode-aidesktop\resources\opencode-cli.exe'
python -m scripts.hw4_service --opencode $cli
```

Если ключ уже задан в окружении, запустите `python -m scripts.hw4_service`. Без обоих способов авторизации доступны предварительный выбор и проверка готовности. В этом случае `/route` вернёт 503. Веса классификатора уже включены в репозиторий. Дополнительно скачивать генераторы не требуется.

Во втором терминале проверьте готовность и отправьте запрос. Обращение к `/route` расходует квоту подписки.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
$body = '{"text":"Напиши функцию на Python, которая возвращает сумму двух чисел."}'
$payload = [Text.Encoding]::UTF8.GetBytes($body)
Invoke-RestMethod "$base/predict" -Method Post -ContentType application/json -Body $payload
Invoke-RestMethod "$base/route" -Method Post -ContentType application/json -Body $payload | ConvertTo-Json -Depth 8
```

Для Bash можно использовать тот же сервер и следующий запрос.

```bash
curl -s http://127.0.0.1:8000/route -H 'Content-Type: application/json' -d '{"text":"Напиши басню о лисе."}'
```

Первая ступень использует TF-IDF и логистическую регрессию. Если уверенность ниже 0,50 или длина превышает 1 024 токена, `/predict` сообщает `needs_jev`. Ручка `/route` в этом случае вызывает Jev 1.14, затем отправляет текст выбранному генератору. Сведения о расходе квоты и тарифной стоимости хранятся отдельно. При достижении 95% квоты обработка останавливается.

По умолчанию действует лимит 4 096 токенов. Предварительная политика основана на [полностью собранных частях повторного эксперимента](reports/hw3/revision/limit-4096/README.md). Для исходной политики ДЗ №3 передайте `"max_tokens":384`. Параметр `strategy` принимает `B0`, `B1` или `MVP`.

### Воспроизведение измерений

Для проверки без расхода квоты используйте следующие команды.

```bash
python -m unittest discover -s tests -p "test_hw4.py" -v
python -m scripts.hw4_replay
python -m scripts.hw4_load predict
python -m scripts.hw4_plot
```

Сценарий `predict` запускает отдельный сервер на свободном порту и перезаписывает `reports/hw4/predict.csv`. Вариант `replay` сопоставляет по идентификаторам 60 отложенных заданий и реальные результаты Go из ДЗ №3. Для повторного обучения классификатора выполните подготовку данных из ДЗ №3 до шага `prepare` включительно и запустите `python -m scripts.hw4_export`.

### Нагрузочный тест через подписку Go

Для Windows после установки зависимостей достаточно запустить из корня проекта в PowerShell одну команду.

```powershell
.\run_go.cmd
```

Сценарий использует Python из папки .venv, активного окружения или PATH. Интерпретатор можно указать через переменную окружения HW4_PYTHON. Сначала проверяются каталог и квота. Ключ OPENCODE_API_KEY имеет приоритет. Если его нет, сценарий ищет CLI в стандартной папке OpenCode Desktop и в PATH. При нестандартной установке передайте путь через параметр --opencode.

На других платформах выполните следующие команды в окружении проекта.

```bash
python -m scripts.hw4_load route
python -m scripts.hw4_plot
```

Сценарий расходует квоту подписки. Он прогревает оба пула, затем отправляет по восемь запросов при одном, двух и четырёх клиентах. Часть запросов дополнительно вызывает Jev. При проблемах с доступом или достижении 95% квоты новые запросы останавливаются. Уже начатые обращения могут завершиться. Если CLI не может открыть opencode.log, проверьте, что процесс запущен под учётной записью с доступом к журналу OpenCode. Ключи и содержимое ответов в отчёт не попадают.

**Результат прогона 16 декабря 2026 года.** Все 24 запроса через OpenCode Go завершились с первой попытки без обрывов. MiniMax M4 выполнила 12 заданий на Python, Gemini 4 Argon — 12 литературных. При четырёх клиентах достигнуто 0,382 запроса в секунду, p95 полного ответа составил 16,99 с. Цель в 100 мс на выбор модели не достигнута. На всём наборе p95 выбора составил 1,611 с.

[Исходные измерения](reports/hw4/route.csv) · [Таблица и графики](reports/hw4/route.md) · [Выводы в дизайн-документе](docs/ml_system_design_doc.md#нагрузочное-тестирование-через-подписку-opencode-go)

Повторный запуск обновляет CSV, отчёт и оба графика для `/route`. Поле `list_cost` включает все учтённые вызовы запроса, `allowance` относится к последней попытке генерации. Измерения `/predict` показывают скорость предварительного решения без обращений к Go.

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
