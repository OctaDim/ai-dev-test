# Запуск ИИ-ассистента

Инструкция для Bash Ubuntu 24.04 и Python 3.12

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
LLM_BASE_URL="" python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

**Проверьте**, что в разделе «Найденные источники» указан срок хранения бэкапов БД — **14 дней**.

## 4. Укажите URL и ключ API

**URL и параметры моделей тестовые.** Пример для локальной Qwen (`qwen2.5:7b`). По запросу введите значение `API_KEY` из файла подключения. Для другого сервиса, совместимого с OpenAI API (Chat Completions), подставьте его URL без `/chat/completions` и используйте его ключ.

```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_API_KEY
read -rsp "Ключ API: " LLM_API_KEY; echo
```

## 5. Запустите с моделью

Выполните одну команду для своей модели.

**Qwen** (`qwen2.5:7b` по умолчанию)

```bash
python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

**Luna** или другая модель — подставьте её имя в команду.

```bash
LLM_MODEL="openai/gpt-6-luna" python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

**Проверьте**, что перед источниками появился ответ модели со сроком хранения **14 дней**.
