# FlowScale Neural Training & Export

Полный pipeline для обучения и экспорта нейросетевых моделей интерполяции кадров.

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install torch torchvision onnx onnxruntime pillow
```

### 2. Скачивание датасета (Vimeo-90K)

**Опция A: Triplet Dataset (для интерполяции)**

```bash
# Скачайте с https://data.csail.mit.edu/tofu/
# Разархивируйте в:
D:\vimeo_septuplets\sequences\
```

Структура:
```
D:\vimeo_septuplets\sequences\
├── 00001/
│   ├── 0001/
│   │   ├── im1.png
│   │   ├── im2.png
│   │   ...
│   │   └── im7.png
│   ├── 0002/
│   ...
```

**Опция B: Собственные видео**

Извлеките 7-frame клипы:

```bash
python extract_frames.py --video mygame.mp4 --output data/game_sequences --step 1
```

Структура (альтернативная):
```
data/game_sequences/
├── 00001/
│   ├── frame_0.png
│   ├── frame_1.png
│   ...
│   └── frame_6.png
```

### 3. Обучение модели

```bash
python train_interpolator.py \
    --data D:\vimeo_septuplets\sequences \
    --epochs 120 \
    --bs 4 \
    --lr 2e-4 \
    --crop 256 \
    --out runs/interp
```

**Параметры:**
- `--data`: путь к датасету
- `--epochs`: количество эпох (120 рекомендуется)
- `--bs`: размер батча (4-8 на RTX 3070)
- `--lr`: learning rate (2e-4 стандартный)
- `--crop`: размер кропа (256 или 448 для Vimeo)
- `--out`: директория для сохранения

**Ожидаемый результат:**
```
epoch   1  l1 0.4832
epoch   2  l1 0.4621
...
epoch 120  l1 0.1234
done. best L1 0.1101 -> runs/interp/best.pt
```

### 4. Экспорт в ONNX

После обучения экспортируем в формат для инференса:

```bash
python export_onnx.py \
    --checkpoint runs/interp/best.pt \
    --output models/neural_fg.onnx
```

**Выход:**
```
✓ Export successful!
  File size: 21.4 MB
  Location: models/neural_fg.onnx
```

### 5. Тестирование совместимости

Проверяем что ONNX модель дает такие же результаты как PyTorch:

```bash
python test_onnx_parity.py \
    --checkpoint runs/interp/best.pt \
    --onnx models/neural_fg.onnx
```

**Выход:**
```
==============================================================
Test Case 1: Same frames (t=0.5)
==============================================================
Numerical Comparison:
  Max difference:  3.21e-05
  Mean difference: 1.02e-06
  Tolerance:       1.00e-03
  ✓ PASSED (parity within tolerance)

...

==============================================================
✓ All tests PASSED - ONNX model is compatible!
==============================================================
```

### 6. Интеграция в FlowScale

Копируем модель рядом с `FlowScale.exe`:

```
FlowScale.exe
models/
    └── neural_fg.onnx    ← Поместить здесь
shaders/
    └── ...
```

Запускаем FlowScale с поддержкой neural:

```bash
cmake --build . -DFLOWSCALE_WITH_NEURAL=ON
./build/Release/FlowScale.exe
```

В UI выбираем checkbox "Use Neural Frame Generation".

---

## Детали обучения

### Датасет

**Vimeo-90K Triplet Dataset:**
- 73,171 последовательностей по 7 кадров
- Разрешение: 448×256
- Используется для обучения video interpolation моделей
- Лицензия: Research only (для публикаций)

**Собственные видео:**
- Любые 60 FPS видео с разрешением ≥720p
- Извлекаем последовательности кадров
- Используем реальные игровые сцены для специализации

### Архитектура

```
IFNetLite (легковесная версия RIFE)
├── FlowNet (оптический поток)
│   ├── Level 0: 9 → 64 → 96 → 2 каналов (flow)
│   ├── Level 1: 11 → 64 → 96 → 2 каналов
│   ├── Level 2: 11 → 64 → 96 → 2 каналов
│   └── Level 3: 11 → 64 → 96 → 2 каналов
└── Fusion (blending)
    └── 11 → 64 → 64 → 3 (RGB вывод)
```

**Параметры:**
- ~2.1 млн параметров
- NCHW float32 входы: [1, 3, H, W]
- Выход: [1, 3, H, W]

### Loss function

L1 loss между предсказанием и ground truth кадром:

```
L = ||pred - gt||₁
```

Лучше MSE для сохранения деталей и избежания размытия.

### Обучение на RTX 3070

| Параметр | Значение |
|----------|----------|
| Время эпохи | ~5-10 мин |
| Total время | ~10-15 часов |
| Memory | 6-8 GB VRAM |
| Batch size | 4-8 |
| Convergence | После 50-80 эпох |

---

## Расширенное использование

### Fine-tuning на собственном датасете

Вместо обучения с нуля используем предобученный checkpoint:

```bash
python train_interpolator.py \
    --data my_game_sequences \
    --checkpoint runs/interp/best.pt \
    --epochs 50 \
    --lr 1e-5
```

Меньше epochs и меньше learning rate для адаптации.

### Экспорт разных разрешений

ONNX модель поддерживает произвольные входные разрешения:

```python
# Экспортируем для 1080p
export_to_onnx_resolution(best_pt, output.onnx, height=1080, width=1920)
```

### Несколько моделей

Обучите несколько моделей для разных сценариев:

```bash
# Быстрая модель (лайт)
python train_interpolator.py --data vimeo --crop 256 --bs 8 -out runs/light

# Качественная модель
python train_interpolator.py --data vimeo --crop 448 --bs 4 --out runs/quality

# Игровая модель (на вашем датасете)
python train_interpolator.py --data my_games --crop 448 --out runs/gaming
```

Используйте разные модели в разных профилях игр.

---

## Оценка качества

После обучения проверьте качество:

### Визуальное сравнение

```python
from PIL import Image
import torch
from train_interpolator import IFNetLite

model = IFNetLite().eval()
model.load_state_dict(torch.load("best.pt")["state"])

# Загружаем кадры
frame1 = Image.open("frame1.png")
frame2 = Image.open("frame2.png")

# Предсказываем промежуточный
with torch.no_grad():
    pred = model(to_tensor(frame1).unsqueeze(0),
                 to_tensor(frame2).unsqueeze(0),
                 torch.tensor([[0.5]]))

# Сохраняем результат
save_image(pred, "interpolated.png")
```

### Метрики

| Метрика | Формула | Интерпретация |
|---------|---------|---------------|
| **L1 Loss** | mean(\|pred - gt\|) | Прямое сравнение, 0.1-0.3 хорошо |
| **SSIM** | Structural Similarity | 0.9+ отличный результат |
| **PSNR** | Peak Signal-to-Noise | 30+ дБ хорошо |
| **LPIPS** | Learned perceptual metric | 0.1-0.2 хорошо (требует отдельной модели) |

---

## Troubleshooting

### "RuntimeError: (1, 9, H, W) could not be broadcast"
**Решение:** Убедитесь что используете исправленный `train_interpolator.py` с архитектурой 9→11 каналов.

### Loss застревает на высоком значении
**Решение:** Снизьте learning rate с 2e-4 на 1e-4, или используйте more samples per epoch.

### Out of memory
**Решение:** Снизьте `--bs` с 4 на 2, или `--crop` с 448 на 256.

### ONNX модель медленнее чем PyTorch
**Решение:** Убедитесь что используется DirectML (GPU) а не CPU:
```python
sess_opts = ort.SessionOptions()
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession("model.onnx", sess_opts, 
    providers=['DmlExecutionProvider'])  # ← DirectML для GPU
```

---

## Справка команд

```bash
# Обучение
python train_interpolator.py --data <path> --epochs 120

# Экспорт ONNX
python export_onnx.py --checkpoint runs/interp/best.pt --output models/neural_fg.onnx

# Тестирование
python test_onnx_parity.py --checkpoint runs/interp/best.pt --onnx models/neural_fg.onnx

# Извлечение кадров из видео
ffmpeg -i input.mp4 -vf fps=60 frames/frame_%06d.png

# Создание 7-frame последовательностей
python create_sequences.py --frames frames/ --output sequences/ --length 7
```

---

## Лицензия

Код обучения: MIT  
Vimeo-90K датасет: Research use only (для научных работ)  
Собственные модели: Ваша собственность

Используйте обученные модели только в коммерческих продуктах если у вас есть права на датасет.
