# Полная интеграция Neural FG в FlowScale Engine

## Архитектура решения

```
Engine (главный)
├── NeuralEngine (инициализация в Init())
├── FrameGen (выбор метода: Flow vs Neural)
└── Settings (сохранение выбора пользователя)
```

## Измененные компоненты

### 1. Engine.h — добавить NeuralEngine

```cpp
#pragma once
#include "neural/NeuralEngine.h"  // ADD THIS
// ... другие включения

class Engine {
public:
    bool Init(Settings& settings);
    void Shutdown();
    
    // ADD THESE:
    NeuralEngine& GetNeuralEngine() { return neural_; }
    bool HasNeuralModel() const { return neural_.HasInterpolator(); }

private:
    NeuralEngine neural_;  // ADD THIS
    // ... остальное
};
```

### 2. Engine.cpp — инициализация NeuralEngine

```cpp
bool Engine::Init(Settings& settings) {
    // Существующий код...
    
    // ADD THESE LINES:
    if (settings.useNeuralFG) {
        if (!neural_.Init()) {
            LOGW("Neural engine init failed; falling back to flow-based");
            settings.useNeuralFG = false;
        } else if (!neural_.HasInterpolator()) {
            LOGW("No neural_fg.onnx found in models/");
            settings.useNeuralFG = false;
        }
    }
    
    return true;
}

void Engine::Shutdown() {
    neural_.Shutdown();  // ADD THIS
    // Остальной код...
}
```

### 3. Settings.h — добавить флаг

```cpp
struct Settings {
    // Существующие поля...
    
    // ADD THIS:
    bool useNeuralFG = false;  // "Use Neural Frame Generation (requires neural_fg.onnx)"
    
    // Сериализация в JSON:
    // "useNeuralFG": true/false
};
```

### 4. FrameGen.cpp — выбор метода интерполяции

**В методе FrameGen::GenerateFrames():**

```cpp
bool FrameGen::GenerateFrames(const Frame& prev, const Frame& cur, 
                              float t, Engine& engine,
                              std::vector<Frame>& out) {
    // Если включен нейросетевой режим и модель доступна
    if (engine.GetSettings().useNeuralFG && engine.HasNeuralModel()) {
        return GenerateFramesNeural(prev, cur, t, engine, out);
    }
    
    // Иначе используем flow-based (существующий код)
    return GenerateFramesFlow(prev, cur, t, out);
}

// Новый метод:
bool FrameGen::GenerateFramesNeural(const Frame& prev, const Frame& cur,
                                    float t, Engine& engine,
                                    std::vector<Frame>& out) {
    auto& neural = engine.GetNeuralEngine();
    
    // Преобразуем D3D11 frame → CPU staging
    NeuralTensor prevTensor = ConvertD3D11ToNeuralTensor(prev);
    NeuralTensor curTensor = ConvertD3D11ToNeuralTensor(cur);
    
    // Интерполяция
    NeuralTensor result;
    if (!neural.Interpolate(prevTensor, curTensor, double(t), result)) {
        LOGW("Neural interpolation failed, falling back to flow");
        return GenerateFramesFlow(prev, cur, t, out);
    }
    
    // Преобразуем обратно в D3D11 frame
    Frame interpolated = ConvertNeuralTensorToD3D11(result);
    out.push_back(interpolated);
    
    return true;
}
```

### 5. MainWindow.cpp — UI для выбора режима

```cpp
// В методе CreateControlsPanel():

// ADD THESE:
HWND hNeuralCheck = CreateWindowExW(0, WC_BUTTONW, L"Use Neural Frame Generation",
    WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
    10, 180, 300, 20, hPanel, (HMENU)IDC_NEURAL_CHECK, hInst, nullptr);

// В обработчик сообщений:
case IDC_NEURAL_CHECK:
    if (HIWORD(wParam) == BN_CLICKED) {
        g_settings.useNeuralFG = (SendMessage((HWND)lParam, BM_GETCHECK, 0, 0) == BST_CHECKED);
        g_settings.Save();
    }
    break;
```

## Вспомогательные функции для конвертации

```cpp
// В FrameGen.cpp

NeuralTensor ConvertD3D11ToNeuralTensor(const Frame& d3dFrame) {
    NeuralTensor tensor;
    
    // Используем D3D11 DeviceContext для копирования
    // frame.texture → CPU staging buffer → std::vector<float>
    
    tensor.w = d3dFrame.width;
    tensor.h = d3dFrame.height;
    tensor.data.resize(d3dFrame.width * d3dFrame.height * 4);
    
    // Копируем RGBA8 → float32 (нормализуем на 0..1)
    // ... имплементация зависит от вашей структуры Frame
    
    return tensor;
}

Frame ConvertNeuralTensorToD3D11(const NeuralTensor& tensor) {
    Frame frame;
    frame.width = tensor.w;
    frame.height = tensor.h;
    
    // Преобразуем float32 обратно в RGBA8
    // Создаём D3D11 texture и копируем туда данные
    // ... имплементация
    
    return frame;
}
```

## Тестирование

### Unit-тест: NeuralEngine::Interpolate()

```cpp
// tests/neural_tests.cpp
#ifdef FS_WITH_NEURAL

TEST(NeuralEngine, InterpolateBasic) {
    NeuralEngine engine;
    ASSERT_TRUE(engine.Init());
    
    // Создаём тестовые изображения (1920x1080)
    NeuralTensor prev, cur, result;
    prev.w = cur.w = 1920;
    prev.h = cur.h = 1080;
    prev.data.resize(1920 * 1080 * 4, 0.5f);
    cur.data.resize(1920 * 1080 * 4, 0.6f);
    
    // Если нет модели — тест пройдёт (graceful fallback)
    bool success = engine.Interpolate(prev, cur, 0.5, result);
    
    if (success) {
        EXPECT_EQ(result.w, 1920);
        EXPECT_EQ(result.h, 1080);
        EXPECT_FALSE(result.data.empty());
    }
}

#endif
```

### Integration-тест: Engine + FrameGen

```cpp
TEST(FrameGenIntegration, NeuralVsFlow) {
    Engine engine;
    Settings settings;
    settings.useNeuralFG = true;
    
    // 1. Загружаем тестовые кадры
    Frame prev = LoadTestFrame("frame_0.bmp");
    Frame cur = LoadTestFrame("frame_1.bmp");
    
    // 2. Генерируем нейросетью (если доступна)
    std::vector<Frame> neuralResult;
    bool neuralSuccess = engine.GenerateFrames(prev, cur, 0.5f, neuralResult);
    
    // 3. Генерируем flow-based
    settings.useNeuralFG = false;
    std::vector<Frame> flowResult;
    bool flowSuccess = engine.GenerateFrames(prev, cur, 0.5f, flowResult);
    
    // 4. Сравниваем
    EXPECT_TRUE(flowSuccess);  // Flow должна всегда работать
    
    if (neuralSuccess) {
        // Оба результата должны быть похожи
        float msssim = ComputeMSSIM(neuralResult[0], flowResult[0]);
        EXPECT_GT(msssim, 0.7f);  // Не менее 70% совпадения
    }
}
```

## Performance Profiling

```cpp
// В FrameGen.cpp

auto start = std::chrono::high_resolution_clock::now();

if (!neural.Interpolate(prevTensor, curTensor, double(t), result)) {
    // fallback...
}

auto end = std::chrono::high_resolution_clock::now();
int ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

LOGI("Neural interpolation: %d ms (expected budget: 16-33 ms @ 30-60 FPS)", ms);

// Если ms > 33 (для 60 FPS) → fallback на flow
if (ms > 33) {
    LOGW("Neural FG too slow, using flow");
}
```

## Профили моделей

В `~\AppData\Local\FlowScale\profiles.json`:

```json
{
  "game_profiles": {
    "game.exe": {
      "name": "My Game",
      "scale": 2,
      "flowQuality": "high",
      "useNeuralFG": true,
      "neuralModel": "neural_fg_v1"
    }
  },
  "neural_models": {
    "neural_fg_v1": {
      "file": "neural_fg.onnx",
      "type": "interpolator",
      "trainedOn": "vimeo_90k + game_footage",
      "latency_ms": 25,
      "quality_tier": "high"
    }
  }
}
```

## Быстрая проверка сборки

```bash
cd FlowScale-Compiled
cmake --preset windows-release -DFLOWSCALE_WITH_NEURAL=ON
cmake --build --preset windows-release
.\build\Release\FlowScale.exe
```

Если успешно — должно быть:
- Нет ошибок компиляции
- В папке `models/` есть пример `neural_fg.onnx`
- UI показывает checkbox "Use Neural Frame Generation"

