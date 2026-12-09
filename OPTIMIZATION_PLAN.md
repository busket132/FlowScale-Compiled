# FlowScale RTX 3070 Laptop Optimization Plan

## Current Issues
- Flow GPU: 30.2ms (должно ~5-10ms)
- Submit: 31s (должно <1ms) 
- Flow grid: 128x72 (слишком большая)
- x2 не запускается

## Optimization Strategy

### 1. Grid Size Optimization
**Current**: gridStep=8 при 2560x1440 → 320x180 сетка (слишком большая для мобилы)
**Target**: gridStep=20 (Performance mode) → 128x72 сетка
- 7x меньшеDispatchThreadID группировок
- 50x меньше точек optical flow

### 2. Coarse-to-Fine Aggression
**Current**: coarseR_=12 (25x25 search space)
**Optimizations**:
- Performance: coarseR_=3 (7x7) + NO refine pass
- Balanced: coarseR_=5 (11x11) + light refine
- Quality: coarseR_=7 (15x15) + refine

### 3. Half-Precision Flow Storage
**Current**: R16G16B16A16_FLOAT для flow (8 bytes/pixel)
**Target**: R8G8B8A8_UNORM (4 bytes/pixel, quantized)
- 2x экономия памяти/bandwidth
- Шейдер-уровня quantization/dequantization

### 4. Compute Shader Optimizations
- Reduce texture reads в SAD (от 25 to 5 samples)
- Aggressive loop unrolling в coarse search
- Branch elimination где возможно
- Shared memory caching для refine pass

### 5. D3D11 Dispatch Optimization
- Batch DispatchThreadID calls (нет flush между)
- Reduce draw/compute calls (combine if possible)
- Remove redundant resource bindings
- Timing queries: только 2 вместо 4

### 6. Targeted Shader Reductions
**rgba_to_y.hlsl**: Прямой RGB→Y без интермедиата
**flow_coarse.hlsl**: 3x3→5-sample SAD, coarseR аргумент
**flow_refine.hlsl**: Skip если low-confidence coarse
**warp_blend.hlsl**: Early-exit для low-confidence (уже есть)

### 7. Performance Presets
```
Performance (x2):
  - gridStep=20 (128x72)
  - coarseR=3, refineR=0, useRefine=false
  - Target: 10-15ms (50fps interpolated from 60fps)

Balanced (x2-x3):
  - gridStep=16
  - coarseR=5, refineR=1, useRefine=true
  - Target: 15-20ms

Quality (x3-x4):
  - gridStep=14
  - coarseR=7, refineR=2, useRefine=true
  - Target: 20-25ms
```

### 8. Expected Gains
- Grid reduction: ~7x dispatch reduction
- SAD optimization: ~2x fewer texture reads
- Half-precision: ~20% memory bandwidth reduction
- Coarse aggression: ~3x fewer search iterations
- **Total expected**: 30ms → 10-15ms (3x speedup)

## Implementation Steps
1. ✓ Analyze current code
2. Add advanced timing instrumentation
3. Optimize flow_coarse.hlsl (SAD + search)
4. Add Performance preset parameters
5. Optimize FrameGen.cpp dispatch batching
6. Add half-precision quantization (optional, Phase 2)
7. Profile and iterate

