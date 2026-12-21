# Отчет по проделанной работе

**Выполнил**: Алексеев Павел, группа 9

## Компоненты Physical AI

Файлы датасетов и обученных моделей: <https://disk.yandex.ru/client/disk/Physical%20AI/Att3-pr3>

Форк practice-3 с измененнымии по заданию файлами: <https://github.com/alphameo/robotics-physical-ai-practice-3/tree/e9e2ac17baf63b1f13f61e96b322791218d016e0>

### Демонстрационный эпизод и структура данных

```bash
python3 teleop.py --demo
```

[`collect_data.py`](https://github.com/alphameo/robotics-physical-ai-practice-3/blob/e9e2ac17baf63b1f13f61e96b322791218d016e0/collect_data.py)

[`visualize_episode.py`](https://github.com/alphameo/robotics-physical-ai-practice-3/blob/e9e2ac17baf63b1f13f61e96b322791218d016e0/visualize_episode.py)

```bash
python3 visualize_epizode.py
```

Out:

```
Images shape: (28, 84, 84, 3), Actions shape: (28, 8)
Step   0: action = [ 1.   -1.    1.   -1.    0.13  0.28  1.    1.  ]
Step  10: action = [-0.07 -0.67  0.18 -1.   -0.14  0.9  -0.1   1.  ]
Step  20: action = [ 0.19  0.84  0.06  1.   -0.09 -1.    0.16 -1.  ]
```

![](./img/episode_frames.png)

### Автоматический сбор видео/action-датасета

[`check_test5_stats.py`](https://github.com/alphameo/robotics-physical-ai-practice-3/blob/e9e2ac17baf63b1f13f61e96b322791218d016e0/scripts/check_test5_stats.py)

#### Таблица сбора

| Датасет     | Seed | Целевое количество | Фактическое количество<br>`dataset.meta.total_episodes` | Статус совпадения    |
| ----------- | ---- | ------------------ | ------------------------------------------------------- | -------------------- |
| `train_1k`  | 42   | 1000               | 1000                                                    | [x] (собираете сами) |
| `eval`      | 100  | 200                | 200                                                     | [x] (собираете сами) |
| `train_10k` | 43   | 10000              | 10000                                                   | [x] (готовый)        |

### Обучение BC-модели и треккинг результата

[`train_bc.py`](https://github.com/alphameo/robotics-physical-ai-practice-3/blob/e9e2ac17baf63b1f13f61e96b322791218d016e0/inference.py)

#### Сводная таблица результатов

`bc_1k` обучен в Google Colab, `bc_10k` взят готовый.

| Метрика                                 | bc_1k  | bc_10k |
| --------------------------------------- | ------ | ------ |
| Финальный train loss (эпоха 100)        | 0.0018 | 0.0017 |
| Финальный eval loss (эпоха 100)         | 0.0342 | 0.0182 |
| Лучший eval loss (минимум за все эпохи) | 0.0340 | 0.0181 |
| Эпоха лучшего eval loss                 | 98     | 91     |

Гипотеза: Наибольший SR даст `bc_10k` с чекпоинтом `best.pt`. eval loss ниже $\Longrightarrow$ меньшее накопление ошибки (compounding error).

![](./img/eval_loss.png)
![](./img/train_loss.png)

### Rollout-оценка BC-моделей и сводная таблица результатов

[`inference.py`](https://github.com/alphameo/robotics-physical-ai-practice-3/blob/e9e2ac17baf63b1f13f61e96b322791218d016e0/inference.py)

| Модель    | Вход                 | Объем данных   | Лучший eval loss | Финальный eval loss | SR (50 ep) | Самая частая ошибка     |
| --------- | -------------------- | -------------- | ---------------- | ------------------- | ---------- | ----------------------- |
| bc_1k     | Image $84 \times 84$ | 1000 эпизодов  | 0.0340           | 0.0342              | 34/50      | cube dropped after lift |
| bc_10k    | Image $84 \times 84$ | 10000 эпизодов | 0.0181           | 0.0182              | 46/50      | cube dropped after lift |
| RL expert | Priveleged state     | N/A (RL)       | N/A              | N/A                 | 49/50      | cube not lifted         |
