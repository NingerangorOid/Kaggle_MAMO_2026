#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/4] Подключение deadsnakes PPA и установка Python 3.12 ==="
sudo apt-get update -y
sudo apt-get install -y software-properties-common curl
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update -y
sudo apt-get install -y python3.12

echo "=== [2/4] Создание виртуального окружения .venv (без системного ensurepip) ==="
python3.12 -m venv --without-pip .venv
source .venv/bin/activate

echo "=== [3/4] Установка pip внутрь .venv ==="
curl -sS https://pypa.io | python

echo "=== [4/4] Установка зависимостей из requirements.txt ==="
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "=== Готово! Окружение .venv настроено. ==="
