# VPg03_Memo_frames

Учебный проект: простой агент на LangChain / LangGraph.

Агент умеет:

- искать факты в локальной базе знаний (`get_facts`);
- выполнять арифметические вычисления (`calculate`);
- отдавать демонстрационные данные о погоде (`get_weather_data`);
- возвращать ответ в строгом формате — список строк (`FormatResponse`);
- помнить историю диалога в рамках одного `thread_id`;
- работать в интерактивном или демо-режиме.

## Установка

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Создай файл `.env` в корне проекта:

```env
OPENAI_API_KEY=твой_ключ
OPENAI_BASE_URL=https://api.proxyapi.ru/openai/v1
CHAT_MODEL=gpt-4o-mini
AGENT_MODE=interactive
```

## Запуск

Интерактивный режим:

```powershell
python main.py
```

Демо-режим:

```powershell
python main.py --demo
```

Один вопрос сразу:

```powershell
python main.py "сколько будет 1975+23?"
```

Режим по умолчанию задаётся в `.env`:

```env
AGENT_MODE=interactive
```

или:

```env
AGENT_MODE=demo
```

Флаги `--interactive` и `--demo` переопределяют значение из `.env`.

## Структура

- `main.py` — агент, инструменты, модель, память и запуск;
- `requirements.txt` — зависимости;
- `.env` — ключи и настройки (не коммитится);
- `.gitignore` — исключает `.env`, `venv`, `__pycache__` и документы Word.

## Примечания

- `get_weather_data` возвращает демонстрационные данные, а не реальный прогноз.
- Файлы `.docx` остаются на диске, но не попадают в git.
- `InMemorySaver` хранит память только до завершения программы.
