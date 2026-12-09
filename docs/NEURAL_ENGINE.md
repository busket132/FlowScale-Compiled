# Neural experiments — training and ONNX inference status

This document describes experimental code under `src/neural/`. It is not a description of a
feature currently active in the FlowScale runtime. The application currently uses the
flow-based `src/framegen/` implementation. `Engine` does not instantiate or call
`NeuralEngine`, and placing an ONNX file in `models/` does not change frame generation.

## What exists in the repository

- `src/neural/NeuralEngine.h/.cpp`: an ONNX Runtime wrapper with methods for spatial
  upscaling and frame interpolation.
- `src/neural/training/train_upscaler.py`: experimental training code for a small image
  upscaler.
- `src/neural/training/train_interpolator.py`: experimental training code for a frame
  interpolator.
- `src/neural/training/export_onnx.py`: exports a PyTorch checkpoint to ONNX.

The training scripts are prototypes, not a validated end-to-end training product. In
particular, the interpolation model and sample construction need tests/fixes before a long
training run is useful. Treat any generated checkpoint or ONNX model as experimental until
its input/output contract and numerical output are tested independently.

## Runtime integration status

The optional CMake flag `FLOWSCALE_WITH_NEURAL=ON` compiles `NeuralEngine.cpp` against ONNX
Runtime. This is a build-time inclusion only. The live capture/presentation path currently
uses `FrameGen` and does not invoke `NeuralEngine::Upscale()` or
`NeuralEngine::Interpolate()`.

The current wrapper also needs additional engineering before it can be considered a working
GPU inference path: the DirectML provider is appended to a temporary `SessionOptions` object
during `NeuralEngine::Init()`, but the model sessions are later created with separate options.
Consequently, do not assume that a model session is using DirectML merely because the
provider DLL is present. The current wrapper performs CPU staging/conversion of image data
and has no zero-copy D3D11/ONNX interop.

## Intended model contracts (provisional)

The wrapper assumes float32 NCHW RGB tensors in the range 0..1:

- Upscaler: `src` with shape `[1, 3, H, W]`, returning a 4-D tensor whose spatial dimensions
  are determined by the model.
- Interpolator: `prev` and `cur` with shape `[1, 3, H, W]`, plus scalar `t`; returns an
  image tensor with the same spatial dimensions.

These are assumptions made by the wrapper, not a guarantee that every checkpoint exported by
the training scripts satisfies them. Validate tensor names, shapes, dtype and output range
before using a model.

## Training workflow (experimental)

The repository's training README and scripts are the source of truth for the command-line
arguments and expected dataset layout. At a high level, the intended sequence is:

1. Prepare correctly aligned training samples. For interpolation, each sample must contain
   two endpoint frames and the real intermediate target frame(s) with known temporal position.
2. Run a short smoke test that loads one batch, executes a forward pass, computes loss,
   backpropagates, and saves/reloads a checkpoint. Do not start a multi-hour run until this
   works.
3. Export to ONNX.
4. Run ONNX Runtime separately on a held-out sample and compare the output against the
   PyTorch model.
5. Only after these checks should a future runtime integration connect the model to
   `FrameGen` and the presenter.

For frame-generation work, Vimeo-style triplets/septuplets or extracted game-video sequences
can provide training material, but the dataset must preserve exact frame order and temporal
spacing. Random screenshots without temporal correspondence are not suitable interpolation
supervision.

## What remains before this is a user-facing feature

- Repair and test the current interpolation training code and its sample indexing.
- Add automated PyTorch forward/backward tests and export parity tests.
- Validate ONNX tensor names, shapes, dtype, range and arbitrary `t` behavior.
- Apply the selected execution provider to the actual model sessions.
- Design a GPU-efficient D3D11/ONNX hand-off instead of copying full frames through CPU memory.
- Integrate the model into the `Engine` / `FrameGen` scheduling path with a measured fallback
  when inference misses the output budget.

Until those items are complete, the supported FlowScale mode is flow-based frame generation.
