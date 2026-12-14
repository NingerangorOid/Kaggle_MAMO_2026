#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/3] Установка uv через системный pip ==="
sudo apt-get update -y
sudo apt-get install -y python3-pip
python3 -m pip install --user --upgrade uv
export PATH="$HOME/.local/bin:$PATH"

echo "=== [2/3] Установка Python 3.12 и создание .venv ==="
uv venv --python 3.12 --seed .venv
source .venv/bin/activate

echo "=== [3/3] Установка зависимостей из requirements.txt ==="
uv pip install -r requirements.txt

echo "=== Готово! Окружение .venv настроено. ==="
echo "Для активации окружения выполните: source .venv/bin/activate"
