# LSFG Integration Guide — Технические детали

## Файловая структура

```
FlowScale-Compiled/
├── src/
│   ├── framegen/
│   │   ├── FrameGen.h          ← Расширено: Mode enum, neural_ member
│   │   └── FrameGen.cpp        ← Updated: Init/Shutdown с neural engine
│   ├── neural/
│   │   ├── NeuralEngine.h      ← Поддержка ONNX Runtime
│   │   ├── NeuralEngine.cpp    ← Исправлено: DirectML в реальных сессиях
│   │   ├── training/
│   │   │   ├── train_interpolator.py  ← Исправлено: target_t логика
│   │   │   ├── train_upscaler.py
│   │   │   ├── export_onnx.py
│   │   │   └── README.md
│   │   └── models/
│   ├── core/
│   ├── gfx/
│   ├── scaling/
│   └── util/
├── docs/
│   ├── LOSSLESS_SCALING_FUSION.md   ← Основная документация
│   ├── NEURAL_ENGINE.md              ← Техническая справка
│   └── TRAINING.md
├── bin/
│   └── models/
│       ├── neural_fg.onnx            ← Model file (не в git)
│       └── neural_upscale.onnx       ← Model file (не в git)
├── CMakeLists.txt                    ← FS_WITH_NEURAL флаг
└── CMakePresets.json
```

## Данные потока (Flow of Data)

### Инициализация

```
App::Init()
  ↓
FrameGen::Init(device, width, height, quality, artifactSup)
  ├─ NeuralEngine::Init()
  │   ├─ LoadLibrary("onnxruntime_providers_directml.dll")
  │   ├─ provider_ = "directml" или "cpu"
  │   └─ return true/false (не критично)
  ├─ Compile shaders (flow-based, всегда)
  ├─ Allocate textures (flow-based)
  └─ Ready = true
```

### На каждом новом реальном кадре

```
Input: Real frame rgba8
  ↓
FrameGen::OnNewRealFrame(rgba)
  ├─ Copy to b_.rgba (current)
  ├─ Rotate: a_ ← b_ (previous)
  ├─ ComputeYChain(b_) → Luma pyramid
  ├─ RecomputeFlow() → flowA, flowB (только если Flow mode)
  └─ hasCur_ = true
```

### На каждом шаге интерполяции

```
Input: t ∈ [0, 1] (sub-frame position)
  ↓
FrameGen::Generate(t)
  ├─ Select mode:
  │   ├─ Flow mode:
  │   │   └─ warp_blend(a_.rgba, b_.rgba, flowB, t)
  │   │       → GPU compute shader
  │   │       → out_ (RGBA8)
  │   └─ Neural mode:
  │       ├─ Convert a_.rgba RGBA8 → NeuralTensor (float32)
  │       ├─ Convert b_.rgba RGBA8 → NeuralTensor (float32)
  │       ├─ NeuralEngine::Interpolate(prev, cur, t)
  │       │   ├─ Load model (если еще не загружена)
  │       │   ├─ Convert to NCHW
  │       │   ├─ Run ONNX Session
  │       │   └─ Convert from NCHW → RGBA8
  │       └─ out_ (RGBA8)
  ├─ hasOutput_ = true
  └─ return out_
```

## Компиляция и зависимости

### CMakeLists.txt

```cmake
option(FS_WITH_NEURAL "Enable ONNX Runtime neural modes" ON)

if(FS_WITH_NEURAL)
    find_package(ONNX REQUIRED)  # Или manual vcpkg
    target_compile_definitions(flowscale PRIVATE FS_WITH_NEURAL)
    target_link_libraries(flowscale PRIVATE onnxruntime)
endif()
```

### VCPKG

```json
{
  "name": "flowscale",
  "dependencies": [
    {
      "name": "onnxruntime",
      "version>=": "1.17.0"
    }
  ]
}
```

### Runtime зависимости

Если `FS_WITH_NEURAL=ON`, рядом с exe должны быть:

```
bin/
├── flowscale.exe
├── onnxruntime.dll              (from onnxruntime package)
├── onnxruntime_providers_dml.dll (optional, от onnxruntime)
└── models/
    ├── neural_fg.onnx
    └── neural_upscale.onnx
```

Если `onnxruntime_providers_dml.dll` отсутствует → автоматический fallback на CPU.

## API для интеграции в UI

### Выбор режима

```cpp
// Header
namespace fs {
    class IFrameGenSelector {
    public:
        virtual ~IFrameGenSelector() = default;
        virtual std::vector<std::string> GetAvailableModes() const = 0;
        virtual void SelectMode(const std::string& mode) = 0;
        virtual std::string GetCurrentMode() const = 0;
    };

    // Реализация для ImGui
    class ImGuiFrameGenSelector : public IFrameGenSelector {
        FrameGen* fg_;
        // ...
    };
}

// Usage
auto selector = ImGuiFrameGenSelector(&fg);
auto modes = selector.GetAvailableModes();
// ["Flow-based", "Neural (DirectML)", "Neural (CPU)"]
```

### Телеметрия

```cpp
struct FrameGenStats {
    float flowGpuMs = 0.0f;
    float blendGpuMs = 0.0f;
    std::string provider;  // "directml", "cpu", "none"
    bool neural_available = false;
};

FrameGenStats stats;
stats.flowGpuMs = fg.FlowGpuMs();
stats.blendGpuMs = fg.BlendGpuMs();
stats.provider = std::string(neural.ProviderName().begin(), neural.ProviderName().end());
stats.neural_available = neural.HasInterpolator();
```

## Обработка ошибок

### NeuralEngine Fallback

```cpp
// In FrameGen::Generate()
if (mode_ == Mode::Neural) {
    if (!neural_.HasInterpolator()) {
        LOGW("Neural model not available; falling back to Flow mode");
        mode_ = Mode::Flow;
        return GenerateFlow(t);  // Fallback
    }
    
    if (!GenerateNeural(t)) {
        LOGW("Neural inference failed; falling back to Flow mode");
        mode_ = Mode::Flow;
        return GenerateFlow(t);
    }
}
```

### Graceful Degradation

```
Scenario                           | Behavior
----------------------------------------------------
FS_WITH_NEURAL=OFF                 | Only Flow mode available
neural_fg.onnx missing             | Only Flow mode available
onnxruntime.dll missing            | Error at Init(), Flow mode fallback
onnxruntime_providers_dml.dll      | CPU provider used (slower)
  missing
DirectML unavailable on GPU        | CPU provider used
Model inference fails              | Flow mode fallback + warning
```

## Оптимизация

### Memory footprint

| Компонент | Размер |
|-----------|--------|
| FrameGen (структура) | ~1 KB |
| NeuralEngine | ~50 KB |
| Flow textures (1920x1080) | ~100 MB |
| Neural model (ONNX in-memory) | ~5-20 MB |
| **Total** | **~155 MB** |

### GPU Memory

| Компонент | VRAM |
|-----------|------|
| Luma pyramid (a, b) | 20 MB |
| Flow fields (flowA, flowB) | 10 MB |
| Intermediate tensors | 50 MB |
| **Total** | **~80 MB** |

Оптимизации:
- Использование compute shaders вместо pixel shaders
- Пирамида яркости (1/2, 1/4) вместо полного разрешения
- Переиспользование текстур между кадрами

## Тестирование

### Unit тесты

```cpp
#include <catch2/catch.hpp>
#include "framegen/FrameGen.h"

TEST_CASE("FrameGen mode switching") {
    Device dev;
    FrameGen fg;
    fg.Init(dev, 1920, 1080, FgQuality::Balanced, 0.5f);
    
    REQUIRE(fg.GetMode() == FrameGen::Mode::Flow);
    
    if (NeuralEngine::Compiled()) {
        fg.SetMode(FrameGen::Mode::Neural);
        REQUIRE(fg.GetMode() == FrameGen::Mode::Neural);
        
        // Should fallback if model not available
        if (!neural.HasInterpolator()) {
            auto result = fg.Generate(0.5);
            REQUIRE(fg.GetMode() == FrameGen::Mode::Flow);
        }
    }
}
```

### Integration тесты

```bash
# Используя test framework:
cd tests/
pytest test_lsfg_integration.py -v

# Manual visual test:
python tools/compare_modes.py --input video.mp4 --output result.mp4
```

## Debugging

### Логирование

Уровни логирования в NeuralEngine:
- `LOGI()`: Инициализация, выбор провайдера
- `LOGW()`: Недоступные модели, fallback
- `LOGE()`: Ошибки загрузки, инференса

### Профилирование

```cpp
int slot = fg.BeginGpuTimer(timers, ema);
// GPU work
fg.EndGpuTimer(timers, slot);
float gpuMs = fg.FlowGpuMs();
```

DirectML профилирование:
```
Инструмент: Windows Performance Analyzer
Категория: DirectML, GPU Compute
```

## Эмиграция/Обновление

### С предыдущей версии FlowScale

1. Проверить `FrameGen.h` на API изменения
2. Обновить вызовы `OnNewRealFrame()` / `Generate()`
3. Если используется custom режим, реализовать `IFrameGenerator`

```cpp
// Old API (still works, но расширено)
auto frame = fg.Generate(0.5);  // Flow mode by default

// New API (опционально)
fg.SetMode(FrameGen::Mode::Neural);
auto frame = fg.Generate(0.5);  // Neural mode if available
```

### С LSFG (original)

Mapping функций:
```
LSFG::InterpolateFrame()  → FrameGen::Generate()
LSFG::SetQuality()        → FrameGen::ApplySettings()
LSFG::UseNeural()         → FrameGen::SetMode(Mode::Neural)
LSFG::GetStats()          → FrameGen::FlowGpuMs() + neural_.ProviderName()
```
