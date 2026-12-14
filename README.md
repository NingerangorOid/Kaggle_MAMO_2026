Прогноз продаж SKU на три месяца

Воспроизводимое решение итогового проекта МАМО и соревнования
UTMN SKU Sales Forecast 2026.
Полносвязная нейросеть (ResidualMLP на чистом NumPy) обучается на CPU без GPU и объединяется с робастным статистическим прогнозом. Все входные данные читаются из data/; конфиденциальные данные компании в репозитории не публикуются.

Быстрый запуск на Ubuntu 20.04

Для работы требуются зафиксированные версии библиотек из requirements.txt и Python 3.12.

1. Клонирование репозитория и установка Python 3.12

bash
git clone https://github.com/NingerangorOid/Kaggle_MAMO_2026.git
cd Kaggle_MAMO_2026

sudo apt update && sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update && sudo apt install -y python3.12 python3.12-venv
Используйте код с осторожностью.

2. Создание окружения и установка зависимостей

bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Используйте код с осторожностью.

3. Подготовка данных, запуск и просмотр метрик

Поместите оригинальные файлы соревнования (train.csv, test.csv, sample_submission.csv) в папку data/, затем выполните полный цикл расчёта:
bash
python run.py all
Используйте код с осторожностью.
После завершения (около 10–15 секунд) сформируются итоговый файл посылки submission.csv (4968 строк, столбцы id,prediction) и обновлённый отчёт REPORT.md. Посмотреть итоговые значения WAPE, MASE и сравнение с бейзлайнами можно в терминале:
bash
cat REPORT.md
cat artifacts/validation_metrics.csv
Используйте код с осторожностью.

4. Проверка формата посылки и детерминированности (WAPE)

Вычисления полностью детерминированы: до импорта NumPy ограничивается многопоточность BLAS (OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1), а генераторы случайных чисел фиксируются константой из config.json. Убедиться, что повторный запуск даёт идентичный WAPE (расхождение 0.000000), можно командами:
bash
python scripts/check_submission.py submission.csv
python scripts/verify_official_metrics.py
python scripts/verify_reproduction.py
Используйте код с осторожностью.

Полученный результат

На независимом контрольном периоде (holdout: сентябрь — ноябрь 2021 года) выбранная модель показывает WAPE 0.239192. Выбор модели и весов ансамбля выполняется строго по четырём более ранним временным срезам скользящей валидации без использования контрольного периода.
• Сезонный baseline (12 мес. назад): 0.311063
• Среднее за последние 12 месяцев: 0.275332
• Последний известный месяц: 0.380446
• Выбранная модель (blend:robust_blend:0.5): 0.239192
Полные таблицы метрик (Pooled WAPE, Holdout WAPE, медиана MASE и доля SKU с MASE < 1) приведены в REPORT.md.

Состав проекта

text
config.json                       гиперпараметры нейросети, сид и срезы валидации
run.py                            главная точка запуска (inspect / validate / train / predict / all)
requirements.txt                  зафиксированные версии зависимостей
src/sku_forecast/
  data.py                         чтение wide/long CSV, аудит и строгая проверка ключей
  features.py                     лаги, скользящие статистики, сезонность и базовые прогнозы
  neural.py                       ResidualMLP на NumPy (ReLU, взвешенный MAE, Adam, L2)
  metrics.py                      расчёт WAPE и сезонной MASE
  pipeline.py                     скользящая валидация, отбор модели, обучение и генерация отчёта
scripts/                          утилиты проверки формата посылки, метрик и воспроизводимости
tools/evaluate_sku.py             эталонный скрипт оценки метрик
tests/                            юнит-тесты метрик, отсутствия утечек и градиентов
artifacts/                        сохранённые веса (.npz), метрики и манифест с SHA-256 хэшами
submission.csv                    итоговый файл предсказаний для Kaggle
data/                             директория для входных данных (исключена из Git)

Используйте код с осторожностью.

Доступные режимы запуска run.py

• python run.py all — полный прогон: аудит данных, скользящая валидация, обновление REPORT.md, обучение на всей истории и сохранение submission.csv.
• python run.py inspect — проверка входных файлов и вывод статистики панели без обучения.
• python run.py validate — прогон валидации и пересчёт REPORT.md.
• python run.py train — финальное обучение по уже выбранной конфигурации.
• python run.py predict — генерация submission.csv по сохранённым весам из artifacts/ с проверкой контрольных сумм входных файлов.