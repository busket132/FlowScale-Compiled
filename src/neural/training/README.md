# Neural Frame Interpolation Training & Export

Полный pipeline для обучения и экспорта моделей интерполяции кадров для LSFG.

## Быстрый старт (5 минут)

### 1. Создать и экспортировать demo модель (без данных)

```bash
# Создаст компактную модель на синтетических данных и экспортирует в ONNX
python create_demo_model.py --epochs 10 --out demo_neural_fg.onnx --verify

# Проверить модель
python test_onnx_parity.py --model runs/demo/model.pt --onnx demo_neural_fg.onnx --verbose
```

После этого скопируйте `demo_neural_fg.onnx` в `bin/models/neural_fg.onnx` и используйте.

### 2. Обучить на реальных данных (Vimeo-90k)

```bash
# Скачайте Vimeo-90k (требует регистрации)
# https://vimeo.com/90k-dataset

python train_interpolator.py \
  --data /path/to/vimeo_septuplets/sequences \
  --epochs 120 \
  --bs 8 \
  --lr 2e-4 \
  --out runs/interp

# После обучения экспортировать в ONNX
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg.onnx \
  --verify --test-inference
```

## Скрипты

### `train_interpolator.py`

Обучение компактной RIFE-lite сети на видеопоследовательностях.

**Использование:**
```bash
python train_interpolator.py --data <dataset_path> [options]
```

**Параметры:**
- `--data PATH` ⭐ **Требуется** — Путь к датасету (Vimeo-90k или пользовательские последовательности)
- `--epochs N` — Эпохи обучения (default: 120)
- `--bs N` — Размер batch (default: 4, увеличьте на GPU с большой памятью)
- `--lr FLOAT` — Learning rate (default: 2e-4)
- `--crop INT` — Случайный crop размер для augmentation (default: 256)
- `--out PATH` — Выходная папка для моделей (default: runs/interp)

**Выход:**
- `runs/interp/best.pt` — Лучшая модель (по L1 loss на валидации)

**Формат датасета:**

Vimeo-90k структура:
```
vimeo_septuplets/sequences/
├── 00001/
│   ├── 0001/
│   │   ├── im1.png .. im7.png  (7 последовательных кадров)
│   │   └── ...
│   └── ...
└── ...
```

Альтернативный формат (любые видео):
```
my_sequences/
├── seq_1/
│   ├── frame_0.png .. frame_6.png
├── seq_2/
│   ├── frame_0.png .. frame_6.png
└── ...
```

### `export_onnx.py`

Экспортирует обученную PyTorch модель в ONNX Runtime-совместимый формат.

**Использование:**
```bash
python export_onnx.py --model runs/interp/best.pt --out models/neural_fg.onnx [options]
```

**Параметры:**
- `--model PATH` ⭐ **Требуется** — Путь к обученной модели
- `--out PATH` ⭐ **Требуется** — Где сохранить ONNX файл
- `--shape H W` — Размер входа для экспорта (default: 256 256)
  - **Важно**: ONNX сохраняет динамические оси, поэтому модель работает с любым разрешением
- `--opset N` — ONNX opset версия (default: 14, совместим с ONNX Runtime 1.15+)
- `--device cuda|cpu` — Где загрузить модель для экспорта (default: cuda если доступен)
- `--verify` — Проверить ONNX структуру после экспорта
- `--test-inference` — Протестировать инференс на ONNX Runtime

**Выход:**
- `models/neural_fg.onnx` — ONNX модель (ready-to-use)

**Пример с проверкой:**
```bash
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg.onnx \
  --shape 256 256 \
  --device cuda \
  --verify \
  --test-inference
```

### `test_onnx_parity.py`

Проверяет численное совпадение между PyTorch и ONNX моделями.

**Использование:**
```bash
python test_onnx_parity.py --model runs/interp/best.pt --onnx models/neural_fg.onnx [options]
```

**Параметры:**
- `--model PATH` ⭐ **Требуется** — PyTorch модель
- `--onnx PATH` ⭐ **Требуется** — ONNX модель
- `--device cuda|cpu` — PyTorch device (default: cuda если доступен)
- `--verbose` — Подробный вывод для каждого теста

**Результаты:**
- Запускает 8 тестов на разных разрешениях и значениях `t`
- Вычисляет Mean/Max/Std ошибку
- Выводит PSNR (должен быть высокий, >40 dB)
- Результат:
  - ✓ PASS если max_error < 1e-3
  - ⚠ WARN если max_error < 1e-2
  - ✗ FAIL если max_error > 1e-2

**Пример вывода:**
```
Test 1: 64x64 @ t=0.5
  Mean error: 1.23e-07
  Max error:  2.45e-06
  Std error:  5.67e-08
  PSNR:       145.21 dB
  % pixels >1e-3: 0.00%

...

PARITY TEST SUMMARY
===================
✓ PASS: Excellent parity (<1e-4 max error)
Verdict: EXCELLENT
```

### `create_demo_model.py`

Создаёт и обучает компактную модель на синтетических данных без требуемого датасета.

**Использование:**
```bash
python create_demo_model.py --epochs 10 --out demo_neural_fg.onnx [options]
```

**Параметры:**
- `--epochs N` — Эпохи обучения на синтетических данных (default: 10)
- `--out PATH` — Выходной ONNX файл (default: demo_neural_fg.onnx)
- `--shape H W` — Размер входа (default: 128 128)
- `--device cuda|cpu` — Обучение на устройстве (default: cuda если доступен)
- `--verify` — Проверить инференс после экспорта

**Выход:**
- Маленькая ONNX модель (~2 МБ) для тестирования pipeline

**Когда использовать:**
- Быстрое тестирование C++ интеграции (без обучения на реальных данных)
- Проверка ONNX Runtime совместимости
- Для демонстрационных целей

**Характеристики demo модели:**
- 2-уровневая пирамида (вместо 4)
- 32-48 каналов (вместо 64-96)
- ~100k параметров (вместо 1М)
- Обучена на синтетических данных
- Качество: низкое, но демонстрирует pipeline

## Workflow

### Вариант 1: Быстро (для разработки)

```bash
# 1. Создать demo модель
python create_demo_model.py --epochs 5 --out demo_model.onnx --verify

# 2. Скопировать в bin/models/
cp demo_model.onnx ../../bin/models/neural_fg.onnx

# 3. Скомпилировать C++
cd ../../../
cmake -DFS_WITH_NEURAL=ON -B build
cmake --build build --config Release

# 4. Запустить и тестировать
./build/bin/flowscale_app.exe  # или ваше приложение
```

### Вариант 2: Качественно (для продакшена)

```bash
# 1. Скачать Vimeo-90k
# - Перейти на https://vimeo.com/90k-dataset
# - Запросить доступ (требует регистрации)
# - Скачать vimeo_septuplets.zip (~86 GB)

# 2. Обучить модель
python train_interpolator.py \
  --data /mnt/vimeo_septuplets/sequences \
  --epochs 120 \
  --bs 16 \
  --lr 2e-4 \
  --out runs/prod_model

# 3. Экспортировать и проверить
python export_onnx.py \
  --model runs/prod_model/best.pt \
  --out models/neural_fg.onnx \
  --verify --test-inference

python test_onnx_parity.py \
  --model runs/prod_model/best.pt \
  --onnx models/neural_fg.onnx \
  --verbose

# 4. Скопировать и скомпилировать
cp models/neural_fg.onnx ../../bin/models/
cmake -DFS_WITH_NEURAL=ON -B build
cmake --build build --config Release
```

### Вариант 3: Собственный датасет

```bash
# 1. Подготовить видео
# Создать директорию:
# my_sequences/
# ├── scene_1/
# │   ├── frame_0.png
# │   ├── frame_1.png
# │   ...
# │   └── frame_6.png
# └── scene_2/
#     └── ...

# 2. Обучить
python train_interpolator.py \
  --data my_sequences \
  --epochs 60 \
  --bs 8 \
  --out runs/custom

# 3. Экспортировать
python export_onnx.py \
  --model runs/custom/best.pt \
  --out models/neural_fg_custom.onnx \
  --verify
```

## Требования

### Зависимости Python

```bash
pip install torch torchvision pillow numpy
```

Опционально для проверки:
```bash
pip install onnx onnxruntime
```

Версии:
- PyTorch >= 1.9
- ONNX >= 1.10
- ONNX Runtime >= 1.15 (для DirectML поддержки)

### Аппаратное обеспечение

| Задача | Минимум | Рекомендуемо | Идеально |
|--------|---------|--------------|----------|
| Экспорт | CPU | CPU | GPU (для load) |
| Обучение | 8 GB RAM | 24 GB VRAM | 48 GB VRAM |
| Инференс (CPU) | 2 GB RAM | 4 GB RAM | - |
| Инференс (GPU) | 2 GB VRAM | 8 GB VRAM | 24 GB VRAM |

## Интеграция в C++

### 1. Скопировать модель

```bash
cp models/neural_fg.onnx bin/models/
```

### 2. Скомпилировать с поддержкой

```bash
cmake -DFS_WITH_NEURAL=ON ..
cmake --build . --config Release
```

### 3. Использовать в коде

```cpp
#include "framegen/FrameGen.h"

FrameGen fg;
fg.Init(device, width, height, quality, artifactSup);

// Switch to neural mode if available
if (NeuralEngine::Compiled()) {
    fg.SetMode(FrameGen::Mode::Neural);
}

// Use normally
auto frame = fg.Generate(0.5);
```

## Troubleshooting

### Проблема: "Cannot find module train_interpolator"

**Решение:** Убедитесь, что работаете в директории `src/neural/training/`
```bash
cd src/neural/training/
python export_onnx.py ...
```

### Проблема: "CUDA out of memory"

**Решение:** Уменьшить batch size или размер crop
```bash
python train_interpolator.py --data ... --bs 4 --crop 128
```

### Проблема: "ONNX Runtime not found"

**Решение:** Установить onnxruntime
```bash
pip install onnxruntime
```

Или пропустить проверку:
```bash
python export_onnx.py --model ... --out ... # (без --test-inference)
```

### Проблема: "parity test FAIL"

Обычно означает проблему экспорта. Проверьте:
1. Экспортирована ли модель с `opset=14`?
2. Используется ли eval mode?
3. Совпадает ли input_shape в export и test?

```bash
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg.onnx \
  --shape 256 256 \
  --opset 14 \
  --verify --test-inference

python test_onnx_parity.py \
  --model runs/interp/best.pt \
  --onnx models/neural_fg.onnx \
  --verbose
```

## Оптимизация моделей

### Для мобильных устройств

```bash
# Использовать меньший размер входа
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg_mobile.onnx \
  --shape 128 128  # Вместо 256 256
```

### Для реального времени на GPU

```bash
# Убедиться в использовании DirectML на Windows
# или CUDA на Linux
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg_gpu.onnx \
  --device cuda  # Загружать на GPU для export
```

## Лицензирование

- `train_interpolator.py`, `export_onnx.py`, `test_onnx_parity.py`: MIT (FlowScale)
- `create_demo_model.py`: MIT (FlowScale)
- Vimeo-90k датасет: Requires research license from Vimeo

## Ссылки

- [RIFE Frame Interpolation](https://github.com/megvii-research/RIFE)
- [ONNX Runtime C++ API](https://onnxruntime.ai/docs/api/cpp/)
- [Vimeo-90k Dataset](http://toflow.csail.mit.edu/)
- [PyTorch ONNX Export](https://pytorch.org/docs/stable/onnx.html)
