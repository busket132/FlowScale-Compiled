## Unreleased — Edge and release packaging

- Added motion history validation, screen-space edge protection and local motion recovery. Diagnostics record decisions 18 and 19.
- Updated Low latency ×2 scheduling and DXGI timing diagnostics.
- Save presets through a temporary file and report failed deletions.
- Refresh HLSL during incremental builds and reject incomplete or outdated shader packages.
- Isolate optional ONNX builds and publish SHA-256 checksums with tagged packages.
- Moved earlier development notes to `docs/history/`.

## Unreleased — global motion prior acceptance fix

- Fixed a model/pixel confidence double-penalty: aggregate forward/reverse model
  confidence now acts as a model-level validity gate, while each pixel is
  accepted using independent forward/backward and photometric confidence.
- Added separate global-prior rejection codes for invalid model quality,
  texture/edge protection, out-of-bounds coordinates, forward/backward mismatch,
  photometric mismatch, and combined per-pixel confidence.
- Added CPU reference tests for the observed v6 model scores (0.111846/0.140737)
  and every global-prior acceptance/rejection condition.
- Documented the revised thresholds and diagnostic reason codes in
  `docs/GLOBAL_MOTION_ACCEPTANCE_FIX.md`.

## Unreleased — robust global-motion prior and low-texture recovery

- Added a robust affine dominant-scene motion prior using spatially distributed
  RANSAC hypotheses and Tukey IRLS refinement, fitted independently for the
  forward and reverse source-pair flow fields.
- Added conservative low-texture flow propagation from trusted local anchors,
  with luma similarity, edge-strength similarity, path-boundary checks, spatial
  weighting, and robust vector-consensus filtering.
- Added GPU provenance output and global-model diagnostics; generated pixels can
  now be attributed to direct local flow, propagated flow, global prior, or a
  specific fallback path.
- Kept the new compute shaders optional at runtime. Unsupported typed-UAV
  formats or shader compilation disable the respective enhancement and retain
  the raw-flow path.
- Added CPU reference tests for affine camera-motion fitting and edge-aware
  propagation, plus Windows CI compilation of all runtime HLSL using D3DCompiler
  shader model 5.0.
- Corrected global-prior texture/edge classification to sample the model-derived
  current-source coordinate rather than an uncertain local-flow estimate.


## Unreleased — frame interpolation diagnostics

- Added an opt-in one-segment diagnostic export for source A/B, generated
  interpolation samples, optical-flow direction/magnitude, confidence heatmap,
  raw flow vectors and QPC-relative frame timestamps.
- Added a UI switch under Frame Generation. The exporter performs synchronous
  readback once per activation and writes results under `%APPDATA%\FlowScale\diagnostics`.

## Unreleased

- Add an experimental generated-only output test mode. Captured frames remain
  optical-flow inputs, while every scheduled presentation slot is rendered
  through FrameGen instead of submitting source textures directly.

# CHANGELOG: Полные исправления FlowScale для LSFG

## Исправленные файлы

### 1. src/neural/training/train_interpolator.py
**Дата:** 2026-12-09  
**Изменений:** 2 критических исправления

#### Изменение 1: Архитектура сети (строка 48)
```diff
- self.blocks = nn.ModuleList(block(4 + 2 * i) for i in range(4))
+ # Level 0: [imgA(3), imgB(3), diff(3)] = 9 channels
+ # Level 1-3: [corr(9), prior(2)] = 11 channels
+ self.blocks = nn.ModuleList([block(9)] + [block(11) for _ in range(3)])
```
**Почему:** Первый уровень получает 9 каналов (3+3+3), а не 4.

#### Изменение 2: Целевой временной параметр (строки 97-111)
```diff
- def __getitem__(self, i):
-     first = self.seqs[i]
-     ...
-     t = random.choice([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6])
-     lo = int(t * 6)
-     prev, cur = frames[lo], frames[lo + 1]
-     target_t = t * 6 - lo  # ВСЕГДА 0!
-     gt = frames[lo].lerp(frames[lo + 1], target_t)
+     # Выбираем случайный сегмент и положение внутри него
+     segment = random.randint(0, 5)
+     segment_t = random.uniform(0, 1)
+     
+     prev, cur = frames[segment], frames[segment + 1]
+     target_t = segment_t  # Правильное значение [0, 1]
+     gt = prev.lerp(cur, target_t)
```
**Почему:** target_t всегда получалось 0, нейросеть не училась интерполировать.

### 2. src/neural/NeuralEngine.cpp
**Дата:** 2026-12-09  
**Изменений:** 3 критических исправления

#### Изменение 1: Добавлена функция применения DirectML (новая)
```cpp
namespace {

void ApplyDirectMLProvider(Ort::SessionOptions& opts, bool available) {
    if (!available) return;
    try {
        HMODULE dml = GetModuleHandleW(L"onnxruntime_providers_directml.dll");
        if (!dml) dml = LoadLibraryW(L"onnxruntime_providers_directml.dll");
        if (dml) {
            using AppendFn = int(__cdecl*)(OrtSessionOptions*, int);
            const auto append = reinterpret_cast<AppendFn>(
                reinterpret_cast<void*>(GetProcAddress(dml, "OrtSessionOptionsAppendExecutionProvider_DML")));
            if (append) {
                int result = append(opts, 0);
                if (result != 0) LOGW("Failed to append DirectML provider (error %d)", result);
            }
        }
    } catch (...) {
        LOGW("Exception while applying DirectML provider");
    }
}

// ... остальное
```

#### Изменение 2: Переработана Init() (строки 74-101)
```diff
- bool NeuralEngine::Init() {
-     try {
-         Ort::SessionOptions opts;
-         opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
-         opts.SetIntraOpNumThreads(2);
-         
-         // DirectML добавляется к временным opts...
-         HMODULE dml = GetModuleHandleW(...);
-         if (dml) {
-             using AppendFn = ...;
-             if (append(opts, 0) == 0)
-                 provider_ = L"directml";
-         }
-         dmlAvailable_ = provider_ == L"directml";
+         // Новая версия просто проверяет наличие DirectML
+         HMODULE dml = GetModuleHandleW(L"onnxruntime_providers_directml.dll");
+         if (!dml) dml = LoadLibraryW(L"onnxruntime_providers_directml.dll");
+         if (dml) {
+             dmlAvailable_ = true;
+             provider_ = L"directml";
+         } else {
+             dmlAvailable_ = false;
+             provider_ = L"cpu";
+         }
```
**Почему:** Старая версия создавала SessionOptions локально и она выходила из scope. Новая просто проверяет наличие DLL.

#### Изменение 3: Upscale() применяет DirectML (строка 123-125)
```diff
- if (!upscale_->session) {
-     const std::wstring p = ModelsDir() + L"\\neural_upscale.onnx";
-     Ort::SessionOptions opts;
-     opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
-     upscale_->session = std::make_unique<Ort::Session>(..., opts);  // БЕЗ DirectML
- }
+ if (!upscale_->session) {
+     const std::wstring p = ModelsDir() + L"\\neural_upscale.onnx";
+     Ort::SessionOptions opts;
+     opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
+     opts.SetIntraOpNumThreads(2);
+     ApplyDirectMLProvider(opts, dmlAvailable_);  // ← ПРИМЕНЯЕМ перед сессией
+     upscale_->session = std::make_unique<Ort::Session>(..., opts);
+ }
```

#### Изменение 4: Interpolate() применяет DirectML (строка 157-159)
```diff
- if (!interp_->session) {
-     const std::wstring p = ModelsDir() + L"\\neural_fg.onnx";
-     Ort::SessionOptions opts;
-     opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
-     interp_->session = std::make_unique<Ort::Session>(..., opts);  // БЕЗ DirectML
- }
+ if (!interp_->session) {
+     const std::wstring p = ModelsDir() + L"\\neural_fg.onnx";
+     Ort::SessionOptions opts;
+     opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
+     opts.SetIntraOpNumThreads(2);
+     ApplyDirectMLProvider(opts, dmlAvailable_);  // ← ПРИМЕНЯЕМ перед сессией
+     interp_->session = std::make_unique<Ort::Session>(..., opts);
+ }
```
**Почему:** DirectML провайдер теперь применяется к каждой сессии перед её созданием.

### 3. src/neural/training/export_onnx.py (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Скрипт для экспорта обученной PyTorch модели в ONNX формат.

**Использование:**
```bash
python export_onnx.py --checkpoint runs/interp/best.pt --output models/neural_fg.onnx
```

### 4. src/neural/training/test_onnx_parity.py (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Скрипт для проверки совместимости между PyTorch и ONNX моделями.

**Использование:**
```bash
python test_onnx_parity.py --checkpoint runs/interp/best.pt --onnx models/neural_fg.onnx
```

### 5. src/neural/training/README_TRAINING.md (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Полная документация по обучению и экспорту моделей.

### 6. LSFG_FIXES.md (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Подробное описание всех четырёх критических проблем и их решений.

### 7. INTEGRATION_GUIDE.md (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Полный гайд по интеграции NeuralEngine в Engine и UI.

### 8. ИТОГОВОЕ_РЕЗЮМЕ.md (новый файл)
**Дата:** 2026-12-09  
**Статус:** Создан

Краткое резюме всех проблем, статусов и остающихся задач.

---

## Статус по компонентам

| Компонент | Проблема | Статус | Файл |
|-----------|----------|--------|------|
| Архитектура сети | 9 каналов несовместимы | ✅ Исправлено | train_interpolator.py |
| Целевой параметр | target_t = 0 (всегда) | ✅ Исправлено | train_interpolator.py |
| DirectML провайдер | Не применяется к сессиям | ✅ Исправлено | NeuralEngine.cpp |
| Экспорт ONNX | Не реализован | ✅ Добавлено | export_onnx.py |
| Тестирование ONNX | Не реализовано | ✅ Добавлено | test_onnx_parity.py |
| Интеграция в Engine | Не интегрировано | ⏳ Описано в гайде | Engine.cpp |
| UI для выбора режима | Нет checkbox | ⏳ Описано в гайде | MainWindow.cpp |

---

## Как применить исправления

### Вариант 1: Автоматическое применение (Git patch)

Если вы используете Git:

```bash
cd C:\Users\Пользователь\source\FlowScale-Compiled
git apply flowscale-lsfg-fixes.patch
```

### Вариант 2: Ручное применение

1. Замените `src/neural/training/train_interpolator.py`
2. Замените `src/neural/NeuralEngine.cpp`
3. Добавьте `export_onnx.py` и `test_onnx_parity.py`

### Вариант 3: Следуйте изменениям в LSFG_FIXES.md

Пошагово примените каждое изменение согласно документации.

---

## Верификация исправлений

### Дымовой тест для архитектуры

```bash
python -c "
import torch
from train_interpolator import FlowNet
net = FlowNet()
a = torch.randn(1, 3, 256, 256)
b = torch.randn(1, 3, 256, 256)
flows = net(a, b)
print(f'✓ FlowNet OK: {len(flows)} levels')
"
```

**Ожидается:** `✓ FlowNet OK: 4 levels`

### Дымовой тест для target_t

```bash
python -c "
from train_interpolator import SeptupletDataset
ds = SeptupletDataset('path/to/vimeo')
for _ in range(5):
    prev, cur, t, gt = ds[0]
    if t.item() == 0: print('✗ FAIL: target_t = 0'); exit(1)
print('✓ target_t OK')
"
```

**Ожидается:** `✓ target_t OK`

### Тест DirectML применения

```cpp
#include "neural/NeuralEngine.h"
bool result = NeuralEngine().Init();
// После исправления:
// - dmlAvailable_ корректно устанавливается
// - provider_ содержит "directml" или "cpu"
```

---

## Следующие шаги

1. **Тестировать** исправления на локальной машине
2. **Обучить** модель на Vimeo-90K или собственных данных
3. **Экспортировать** в ONNX и проверить совместимость
4. **Интегрировать** NeuralEngine в Engine согласно INTEGRATION_GUIDE.md
5. **Собрать** FlowScale с флагом `-DFLOWSCALE_WITH_NEURAL=ON`
6. **Протестировать** обе режимы (Flow vs Neural) на играх

---

## Поддержка и вопросы

При возникновении ошибок:
1. Проверьте соответствие версии PyTorch/ONNX Runtime
2. Убедитесь что используется исправленный `train_interpolator.py`
3. Смотрите детали в `LSFG_FIXES.md` и `README_TRAINING.md`

