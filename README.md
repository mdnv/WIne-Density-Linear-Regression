# Linear_Regression (Wine Density)

Небольшой проект: обучаем модель (Polynomial Regression) и запускаем веб-страницу (HTML/CSS) через Flask, чтобы вводить 10 признаков и получать прогноз `density`.

## Быстрый старт

### 1) Установка зависимостей

Создай виртуальное окружение и поставь зависимости:

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

### 2) Обучение (один раз)

Запусти обучение — оно создаст артефакты рядом с файлами проекта:

python3 train_model.py

Создаст:
- `train_model.pkl` — обученная модель
- `train_model_plot.png` — график (Actual vs Predicted)
- `model_metrics.json` — метрики (не обязателен для предикта)

### 3) Запуск веб-приложения

python3 app.py

Открой в браузере:
http://127.0.0.1:5000

## Что где лежит

- `app.py` — Flask backend (рендерит HTML и делает predict через `train_model.pkl`)
- `templates/index.html` — HTML-шаблон страницы
- `static/styles.css` — стили страницы
- `train_model.py` — обучение и сохранение артефактов
- `winequality-red.csv` — датасет

## Примечания

- Для предсказания нужен только `train_model.pkl`. Файл `model_metrics.json` нужен лишь для отображения метрик на странице.
- Картинка графика доступна по адресу `/plot` (если `train_model_plot.png` существует).
