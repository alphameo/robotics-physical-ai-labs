# Help

<http://localhost:6006>

## Компоненты Physical AI

### Демонстрационный эпизод и структура данных

#### Ручное управление

<http://localhost:6080/vnc.html>

```bash
python3 teleop.py --save_dir dataset/manual
```

| Клавиша         | Действие                            |
| --------------- | ----------------------------------- |
| Стрелки ← → ↑ ↓ | Перемещение гриппера в плоскости XY |
| PageUp/PageDown | Перемещение по оси Z (вверх/вниз)   |
| Пробел          | Открыть/закрыть гриппер             |
| Enter           | Сохранить эпизод как успешный       |
| Esc             | Отменить текущую попытку            |

#### Парсинг и визуализация эпизода

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 1 \
  --save_dir dataset/demo \
  --only_success
```

```python
# visualize_epsidoe.py
import numpy as np
import matplotlib.pyplot as plt

data = np.load("dataset/demo/episode_0000.npz")
images = data["obs"]  # (T, 84, 84, 3)
actions = data["actions"]  # (T, 8): 7 суставов + гриппер
print(f"Images shape: {images.shape}, Actions shape: {actions.shape}")

steps = [0, 10, 20, 30]
fig, axes = plt.subplots(1, len(steps), figsize=(15, 5))
for i, step in enumerate(steps):
    if step < len(images):
        axes[i].imshow(images[step])
        axes[i].set_title(f"Step {step}")
        axes[i].axis("off")
        # Печатаем полный вектор действия под кадром, а не одно число
        vec = np.array2string(actions[step], precision=2, suppress_small=True)
        print(f"Step {step:>3}: action = {vec}")
plt.savefig("episode_frames.png")
```

```bash
python3 visualize_episode.py
```

### Автоматический сбор видео/action-датасета

```python
# TODO (1): features
features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
            "joint_7",
            "gripper",
        ],
    },
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": [
            "action_1",
            "action_2",
            "action_3",
            "action_4",
            "action_5",
            "action_6",
            "action_7",
            "gripper_action",
        ],
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (84, 84, 3),
        "names": ["height", "width", "channels"],
    },
}

# TODO (2): frame для шага t
frame = {
    "observation.state": state_arr[t].astype(np.float32),
    "action": act_arr[t].astype(np.float32),
    "observation.images.front": obs_arr[t].astype(np.uint8),
    "task": "pick and place cube",
}
```

```bash
pytest tests/test_lerobot_writer.py
```

#### Тестовый сбор пяти эпизодов и проверка через API LeRobot

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 5 \
  --save_dir dataset/test_5 \
  --seed 42 \
  --format lerobot \
  --only_success
```

```python
# scripts/check_test5_stats.py
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(repo_id="local/practice3", root="dataset/test_5")

print(dataset.meta.total_episodes)  # 5
print(dataset.meta.total_frames)  # ~200 (зависит от средней длины эпизода)
print(dataset.meta.fps)  # 20

sample = dataset[0]
print(sample.keys())
print(sample["observation.images.front"].shape)
print(sample["action"].shape)
```

```bash
python3 scripts/check_test5_stats.py
```

#### Сбор датасетов

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 1000 \
  --save_dir dataset/train_1k \
  --seed 42 \
  --format lerobot \
  --only_success
```

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 200 \
  --save_dir dataset/eval \
  --seed 100 \
  --format lerobot \
  --only_success
```

### Обучение BC-модели и треккинг результата

```python
# train_bc.py
import torch.nn.functional as F


def train_step(model, optimizer, obs_batch, action_batch):
    optimizer.zero_grad()
    predicted_actions = model(obs_batch)
    loss = F.mse_loss(predicted_actions, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()
```

```bash
pytest tests/test_train_step.py
```

#### TensorBoard

```bash
tensorboard --logdir logs/ --bind_all --port 6006
```

## написание цикла closed-loop инференса

### `inference.py`

```python
def run_episode_bc(env, policy, device, seed):
    obs = env.reset(seed=seed)
    for step in range(env.episode_length):
        obs_tensor = (
            torch.from_numpy(obs)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            .div(255.0)
        )
        with torch.no_grad():
            action = policy(obs_tensor).squeeze(0).cpu().numpy()
        obs, success, done = env.step(action)
        if done:
            return success, step + 1
    return False, env.episode_length
```

```bash
pytest tests/test_inference_loop.py
```

```bash
ls logs/bc_1k/checkpoints/
ls logs/bc_10k/checkpoints/
```

```bash
python3 inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999

python3 inference.py --checkpoint logs/bc_10k/checkpoints/best.pt --model bc --episodes 50 --seed 999
```

```bash
python3 inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

## Проблемы, тестирование и масштабирование Physical AI

### baseline

```bash
python3 inference.py --checkpoint checkpoints/bc_10k_best.pt \
    --model bc --episodes 50 --seed 999
```

| Параметр                             | Baseline (image-only) |
| ------------------------------------ | --------------------- |
| Состав наблюдений                    | изображение 84×84×3   |
| Объём train-данных                   | 10 000 эпизодов       |
| Эпохи / batch / lr                   | 100 / 64 / 1e-4       |
| Финальный eval loss                  |                       |
| Лучший eval loss (best.pt)           |                       |
| SR (50 эпизодов, seed 999            | / 50                  |
| Характер поведения / типичные ошибки |                       |
