# Запуск ИИ-ассистента

Инструкция для Bash Ubuntu 24.04 и Python 3.12 (Также можно запускать из Windows в WSL2 Ubuntu). Ассистент тестировался в Ubuntu версии 24.04.

## 1. Склонируйте проект

Откройте терминал в пустой папке проекта. Сохраните точку в конце команды.

```bash
git clone https://github.com/OctaDim/ai-dev-test .
```

## 2. Установите окружение

**Все приведённые ниже команды необходимо выполнять из корневой директории проекта, в которой находятся файлы `README.md` и `requirements.txt`.**

Выберите один способ. Оставайтесь в том же терминале.

### Через pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Через uv

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## 3. Запустите без модели

```bash
python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

**Проверьте**, что в разделе «Найденные источники» указан срок хранения бэкапов БД — **14 дней**.

## 4. Укажите URL, имя модели и ключ API

**URL и параметры моделей тестовые.** Ниже приведён пример для локальной Qwen. Для своего сервиса, совместимого с OpenAI API (Chat Completions), укажите базовый URL без `/chat/completions` и имя модели.

**В строку `export LLM_API_KEY` вставлять ключ не нужно.** Когда в терминале появится запрос `Ключ API:`, вставьте ключ и нажмите Enter. Ввод будет скрыт.

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="qwen2.5:7b"
export LLM_API_KEY
read -rsp "Ключ API: " LLM_API_KEY; echo
```

Например: Для Luna через LiteLLM укажите URL шлюза, `LLM_MODEL="openai/gpt-6-luna"` и ключ шлюза.

## 5. Запустите с моделью

```bash
python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

**Проверьте**, что перед источниками появился ответ модели со сроком хранения **14 дней**.
