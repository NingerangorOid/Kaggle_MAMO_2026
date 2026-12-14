#!/usr/bin/env bash
set -e

echo "=== 1. Проверка и установка Python 3.12 (Ubuntu 20.04) ==="
if ! command -v python3.12 &> /dev/null; then
    sudo apt-get update
    sudo apt-get install -y software-properties-common
    sudo add-apt-repository -y ppa:deadsnakes/ppa
    sudo apt-get update
    sudo apt-get install -y python3.12 python3.12-venv
else
    echo "Python 3.12 уже установлен."
fi

echo "=== 2. Создание виртуального окружения .venv ==="
python3.12 -m venv .venv

echo "=== 3. Установка зависимостей из requirements.txt ==="
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# Активируем окружение, если скрипт запущен через `source setup.sh`
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    source .venv/bin/activate
    echo "=== Готово! Окружение активировано. Запускайте: python run.py all ==="
else
    echo "=== Готово! Выполните: source .venv/bin/activate && python run.py all ==="
fi
