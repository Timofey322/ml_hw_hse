# ДЗ1: прогноз цены машины

Домашка по регрессии. По объявлению оцениваем `selling_price`.

## Как запускать

Ноутбук:
`AI_HW1_Regression_with_inference_pro.ipynb`

Приложение:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Модель лежит в `model.pickle`.

## Что делал

Сначала обычный EDA: пропуски, дубли, привёл `mileage`, `engine`, `max_power`, `torque` к числам, пропуски заполнил медианой с train.

Потом модели только на числах: обычная линейка, scaling, Lasso и ElasticNet через GridSearch, плюс L0 жадным отбором признаков.

Дальше добавил категории. Из `name` взял бренд, сделал OHE, обучил Ridge. Качество заметно выросло.

В FE добавил `year2`, `power_per_cc`, `log_km`, `age`, `torque_per_power`. Финально оставил FE + Ridge.

Для бизнеса посчитал долю прогнозов с ошибкой не больше 10% и свою метрику, где недопрогноз штрафуется сильнее.

## Метрики на тесте

| модель | R² |
|---|---|
| LR на числах | ~0.60 |
| Ridge + OHE | ~0.78 |
| FE + Ridge | ~0.79 |

Больше всего дали категории и фичи от года. Хвост очень дорогих машин линейка всё равно ловит плохо. Парсинг `torque` тоже местами кривой.

## Streamlit

Приложение: https://mlhwhse-nfzhxxmiqmrfqeqvnxjb8g.streamlit.app/

В `app.py` три вкладки: EDA, предсказание и веса модели.

Локально:
```bash
streamlit run app.py
```
