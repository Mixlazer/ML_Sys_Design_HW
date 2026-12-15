# Smart LLM Router

Лазарчик Михаил Павлович, ИТМО. Проект курса по дизайну ML-систем.

Маршрутизатор подбирает готовую языковую модель с учётом домена, языка и признаков сложности запроса. Задача — снизить полную стоимость обработки при сопоставимых качестве и задержке. В эксперименте сравниваются фиксированная модель, самый дешёвый допустимый вариант и автоматический выбор по профилям качества. Учитываются локальные вычисления, облачные платежи и расходы всех попыток.

## Домашнее задание №4

[Внедрение и нагрузочное тестирование](docs/ml_system_design_doc.md#4-внедрение) · [Код сервиса](scripts/hw4_service.py) · [Графики](reports/hw4/load.png) · [Исходные замеры](reports/hw4)

### Быстрая проверка без ключа и загрузки моделей

Из корня репозитория запустите сервис на Python 3.12. Обученный классификатор уже входит в репозиторий. Дополнительные пакеты для запуска сервиса не требуются.

```bash
python -m scripts.hw4_service
```

Во втором терминале проверьте готовность и отправьте запрос. Пример для PowerShell.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = '{"text":"Сколько будет 2+2?","max_tokens":24}'
$payload = [Text.Encoding]::UTF8.GetBytes($body)
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $payload
```

Пример для Bash.

```bash
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"text":"Сколько будет 2+2?","max_tokens":24}'
```

Ожидаются статус `planned`, домен `math`, модель `qwen3:4b-instruct-2507-q4_K_M` и пустой список попыток. Для проверки отказа добавьте в JSON поле `"budget_usd":0`. Сервис вернёт HTTP 422 без вызова модели.

### Генерация ответа

Запустите Ollama на порту 11434. Если она уже работает, второй экземпляр не нужен. Загрузите основную и резервную модели. Третья команда нужна для сравнения со стратегией B1.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3:1.7b-q4_K_M
ollama pull qwen3:0.6b-q4_K_M
```

Повторите запрос, заменив `/predict` на `/route`. В PowerShell используйте ранее созданный массив байтов.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/route -Method Post -ContentType application/json -Body $payload | ConvertTo-Json -Depth 6
```

В ответе появятся текст, время, расчётная стоимость и сведения о попытках. При холодном старте предварительно прогрейте модель командой `ollama run qwen3:4b-instruct-2507-q4_K_M "2+2?"`. Переменные окружения сервиса `OLLAMA_PORT` и `OLLAMA_CPU=1` позволяют сменить порт и принудительно выбрать CPU.

Облако отключено. Чтобы разрешить платные обращения к OpenCode Go, оператор должен задать `ALLOW_GO=1` и `OPENCODE_API_KEY` перед запуском. Клиенту также нужно явно указать `"providers":["go","local"]`. Используйте только разрешённые для передачи тексты. В ДЗ №4 облачный маршрут проверен без списаний на подменённом ответе, нагрузка подавалась на локальные модели.

### Проверка и повторение измерений

```bash
python -m unittest discover -s tests -p "test_hw4.py" -v
python -m scripts.hw4_load predict
python -m scripts.hw4_load route
python -m scripts.hw4_plot
```

Каждая команда нагрузки запускает собственный сервер на свободном порту и заменяет одноимённый CSV в `reports/hw4`. Для `route` нужна Ollama с основной моделью. Для повторения условий стенда задайте `OLLAMA_NUM_PARALLEL=1` до запуска Ollama и `OLLAMA_CPU=1` в окружении нагрузочного теста. Построение графика требует Matplotlib из набора `eda` и работает также с готовыми CSV. Для повторного обучения выполните подготовку данных из ДЗ №3 вплоть до `python -m scripts.hw3_run prepare`, затем запустите `python -m scripts.hw4_export` и перезапустите сервис.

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
