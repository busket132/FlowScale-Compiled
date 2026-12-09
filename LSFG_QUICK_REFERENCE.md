# LSFG Quick Reference — Шпаргалка

## ⚡ 5-минутный старт (без датасета)

```bash
# 1. Создать demo модель
cd src/neural/training
python create_demo_model.py --epochs 5 --out demo.onnx --verify

# 2. Скопировать в проект
cp demo.onnx ../../bin/models/neural_fg.onnx

# 3. Скомпилировать
cd ../../..
cmake -DFS_WITH_NEURAL=ON -B build
cmake --build build --config Release

# 4. Использовать в коде
# fg.SetMode(FrameGen::Mode::Neural);
```

---

## 🎬 Обучение на реальных данных

```bash
# 1. Скачать Vimeo-90k (или подготовить свой датасет)

# 2. Обучить модель
python train_interpolator.py \
  --data /path/to/vimeo_septuplets/sequences \
  --epochs 120 \
  --bs 8 \
  --out runs/prod

# 3. Экспортировать и проверить
python export_onnx.py \
  --model runs/prod/best.pt \
  --out models/neural_fg.onnx \
  --verify --test-inference

python test_onnx_parity.py \
  --model runs/prod/best.pt \
  --onnx models/neural_fg.onnx

# 4. Скопировать и скомпилировать
cp models/neural_fg.onnx ../../bin/models/
cmake -DFS_WITH_NEURAL=ON -B build
cmake --build build
```

---

## 💻 C++ API

### Инициализация

```cpp
#include "framegen/FrameGen.h"

Device dev;
dev.Init(...);

FrameGen fg;
fg.Init(dev, 1920, 1080, FgQuality::Balanced, 0.5f);
// NeuralEngine инициализируется автоматически если доступен
```

### Выбор режима

```cpp
// Flow-based (всегда доступен)
fg.SetMode(FrameGen::Mode::Flow);

// Neural (если модель есть)
if (NeuralEngine::Compiled() && neural_.HasInterpolator()) {
    fg.SetMode(FrameGen::Mode::Neural);
}

// Получить текущий режим
auto mode = fg.GetMode();
```

### Генерация кадров

```cpp
// Новый реальный кадр
fg.OnNewRealFrame(textureA);
fg.OnNewRealFrame(textureB);

// Если готово (2+ кадра)
if (fg.Ready()) {
    // Генерировать промежуточный кадр
    auto frame = fg.Generate(0.5);  // t ∈ [0, 1]
    
    // Или в готовый UAV
    fg.GenerateInto(0.5, myUav);
}
```

### Телеметрия

```cpp
float flow_ms = fg.FlowGpuMs();      // GPU время flow pass
float blend_ms = fg.BlendGpuMs();    // GPU время blend pass

auto provider = neural_.ProviderName();  // "directml", "cpu", или "none"
bool has_model = neural_.HasInterpolator();
```

---

## 🔧 Скрипты Python

### export_onnx.py

```bash
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg.onnx \
  --shape 256 256 \
  --opset 14 \
  --device cuda \
  --verify \
  --test-inference
```

**Параметры:**
- `--model PATH` — PyTorch модель ⭐
- `--out PATH` — Выходной ONNX файл ⭐
- `--shape H W` — Input shape (default: 256 256)
- `--opset N` — ONNX opset (default: 14)
- `--device cuda|cpu` — Загрузка модели (default: cuda)
- `--verify` — Проверить ONNX структуру
- `--test-inference` — Тестировать инференс

### test_onnx_parity.py

```bash
python test_onnx_parity.py \
  --model runs/interp/best.pt \
  --onnx models/neural_fg.onnx \
  --verbose
```

**Параметры:**
- `--model PATH` — PyTorch модель ⭐
- `--onnx PATH` — ONNX модель ⭐
- `--device cuda|cpu` — Загрузка PyTorch (default: cuda)
- `--verbose` — Подробный вывод

**Результат:**
```
✓ PASS: Excellent parity (<1e-4 max error)
Verdict: EXCELLENT
```

### create_demo_model.py

```bash
python create_demo_model.py \
  --epochs 10 \
  --out demo_neural_fg.onnx \
  --shape 128 128 \
  --verify
```

**Параметры:**
- `--epochs N` — Эпохи на синтетических данных (default: 10)
- `--out PATH` — Выходной ONNX файл (default: demo_neural_fg.onnx)
- `--shape H W` — Input shape (default: 128 128)
- `--device cuda|cpu` — Обучение на устройстве (default: cuda)
- `--verify` — Проверить инференс

---

## 📂 Файловая структура

```
FlowScale-Compiled/
├── src/
│   ├── framegen/
│   │   ├── FrameGen.h          ✅ ОБНОВЛЕНО (Mode enum)
│   │   └── FrameGen.cpp        ✅ ОБНОВЛЕНО (Init/Shutdown)
│   ├── neural/
│   │   ├── NeuralEngine.h      (не менялся)
│   │   ├── NeuralEngine.cpp    ✅ ИСПРАВЛЕНО (DirectML fix)
│   │   └── training/
│   │       ├── train_interpolator.py      ✅ ИСПРАВЛЕНО (target_t fix)
│   │       ├── export_onnx.py             ✨ НОВОЕ
│   │       ├── test_onnx_parity.py        ✨ НОВОЕ
│   │       ├── create_demo_model.py       ✨ НОВОЕ
│   │       └── README.md                  ✨ НОВОЕ
│   └── ...
├── docs/
│   ├── LOSSLESS_SCALING_FUSION.md         ✨ НОВОЕ
│   ├── LSFG_INTEGRATION.md                ✨ НОВОЕ
│   └── ...
├── bin/
│   └── models/
│       └── neural_fg.onnx    ← Поместить сюда вашу модель
└── LSFG_COMPLETION_REPORT.md              ✨ НОВОЕ
```

---

## 🐛 Troubleshooting

### "Cannot find module train_interpolator"
```bash
cd src/neural/training/
# Убедитесь что работаете ИЗ этой директории
python export_onnx.py ...
```

### "CUDA out of memory"
```bash
# Уменьшить batch size
python train_interpolator.py --data ... --bs 4 --crop 128
```

### "Neural mode не используется"
```cpp
// Проверить:
1. Модель в bin/models/neural_fg.onnx?
2. Скомпилировано с -DFS_WITH_NEURAL=ON?
3. neural_.HasInterpolator() == true?

if (!NeuralEngine::Compiled()) {
    // Перекомпилировать с -DFS_WITH_NEURAL=ON
}
```

### "parity test FAIL"
```bash
# Проверить экспорт:
python export_onnx.py \
  --model runs/interp/best.pt \
  --out models/neural_fg.onnx \
  --shape 256 256 \
  --opset 14 \
  --verify --test-inference
```

---

## 📊 Benchmarks

| Режим | GPU | Speed | Quality |
|-------|-----|-------|---------|
| Flow-based | RTX 3080 | ~2 ms | High (flow artifacts) |
| Neural (DirectML) | RTX 3080 | ~2-3 ms | Very High |
| Neural (CPU) | Ryzen 5900X | ~20 ms | Very High |

---

## 🎯 Сценарии использования

### 1. Video Frame Rate Upsampling
```
24 fps Video → Interpolate → 48 fps
60 fps Video → Interpolate → 120 fps
```

### 2. Game Motion Smoothing
```
Game @ 60 fps → LSFG Neural → Smooth 120 fps output
```

### 3. Super-Resolution
```
Low-res video → Upscale (neural_upscale.onnx) → Interpolate (neural_fg.onnx)
```

---

## 🔗 Ссылки

- [RIFE Frame Interpolation](https://github.com/megvii-research/RIFE)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Vimeo-90k Dataset](http://toflow.csail.mit.edu/)
- [PyTorch ONNX Export](https://pytorch.org/docs/stable/onnx.html)

---

## 📋 Checklist перед использованием

- [ ] Скачана/подготовлена модель (или создан demo)
- [ ] ONNX модель в `bin/models/neural_fg.onnx`
- [ ] Скомпилировано с `-DFS_WITH_NEURAL=ON`
- [ ] `NeuralEngine::Compiled() == true` (проверено в коде)
- [ ] `neural_.HasInterpolator() == true` (логи показывают "NeuralEngine initialized")
- [ ] GPU/CPU провайдер выбран (логи показывают "directml" или "cpu")
- [ ] `FrameGen::Ready()` возвращает true после 2+ кадров
- [ ] `FrameGen::Generate(0.5)` возвращает корректный кадр

---

**Успешного использования LSFG! 🚀**
