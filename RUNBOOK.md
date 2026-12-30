# Запуск ИИ-ассистента

Инструкция для Bash Ubuntu 24.04 и Python 3.12

## 1. Склонируйте проект

Откройте терминал в уже созданной пустой папке проекта и выполните команду.
Благодаря точке в конце команды Git поместит файлы прямо в эту папку.

```bash
git clone https://github.com/OctaDim/ai-dev-test .
```

**Все приведённые ниже команды необходимо выполнять из корневой директории проекта, в которой находятся файлы `README.md` и `requirements.txt`.**

## 2. Установите окружение

Выберите **один** способ и выполните команды в том же терминале.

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

В новом терминале для активации окружения достаточно выполнить `source .venv/bin/activate` в корне проекта.

## 3. Запустите ассистента

### Без модели

Ассистент покажет выдержки из базы знаний.

```bash
export LLM_BASE_URL=""
python -m app.cli "Сколько дней хранятся бэкапы БД?"
```

### С моделью

**URL и параметры моделей тестовые.** Введите базовый URL своего сервиса, совместимого с OpenAI API (Chat Completions), имя модели и ключ. Указывайте адрес без `/chat/completions`, например `https://llm.example.org/v1`.

В тестах использовались GPT-6 Luna через LiteLLM (`openai/gpt-6-luna`) и Qwen через llama.cpp (`qwen2.5:7b`). Для Qwen на сервере установили окно контекста 8192 токена.

Выполните блок целиком. Ключ при вводе не отображается. Если он не нужен, нажмите Enter.

```bash
{
  read -rp "Базовый URL: " LLM_BASE_URL
  read -rp "Имя модели: " LLM_MODEL
  read -rsp "Ключ API: " LLM_API_KEY
  echo
  export LLM_BASE_URL LLM_MODEL LLM_API_KEY
  python -m app.cli "Сколько дней хранятся бэкапы БД?"
}
```

Перед выдержками появится ответ модели. Для этого вопроса правильный срок хранения — **14 дней**.

### Из Python

Выполните этот блок в том же терминале. Python использует выбранный выше режим.

```bash
python - <<'PY'
from app.rag import RAG

print(RAG().ask("Сколько дней хранятся бэкапы БД?")["answer"])
PY
```
