# pymss-core

[中文文档](README_CN.md)

Core model, configuration, and checkpoint package for music source separation.

`pymss-core` is the shared low-level package for higher-level projects such as
`pymss` inference and `pymsst` training. It contains model definitions,
configuration loading, and checkpoint compatibility helpers. It intentionally
does not include inference DSP pipelines, chunked demixing, audio file I/O,
model downloads, catalog management, CLI, HTTP server, WebUI, datasets, losses,
or training loops.

## Install

```bash
pip install pymss-core
```

For local development:

```bash
uv sync --dev
```

Optional MLX backend on Apple Silicon:

```bash
pip install "pymss-core[mlx]"
```

## Device selection

When `pymss_core.device.prepare_device_alias()` resolves an alias to `cuda`,
it preserves the caller's current GPU. This also applies to CUDA-compatible
vendor runtimes. Use `torch.cuda.set_device(index)` to change the current GPU
explicitly. Private backends such as SUPA and MUSA use `PYMSS_DEVICE_INDEX`
for initial selection, defaulting to `0`.

Since Core 0.1.21 ([#23](https://github.com/pymss-project/pymss-core/pull/23), [#29](https://github.com/pymss-project/pymss-core/pull/29)), `device_profile("cuda")` probes the current CUDA device, while `device_profile("cuda:1")` probes the specified index without switching the current device. CUDA capability profiles are cached separately by index. If `PYMSS_DEVICE_BACKEND` is explicitly set, it overrides accelerator vendor detection.

Hygon device names such as `K500SM_AI` and `BW` are recognized as Hygon DCU. For Iluvatar, MetaX and Hygon, preparing the vendor alias installs the low-precision FFT compatibility shim, which promotes low-precision FFT inputs and windows to FP32 as needed. SUPA-specific shims are installed only for the SUPA path. These Core changes do not by themselves fix the upper-level PyMSS `auto`/`cuda` alias preparation; see [pymss#57](https://github.com/pymss-project/pymss/pull/57). Use the Core version pinned by your pymss release.

## Ascend NPU

Install matching PyTorch, `torch_npu`, CANN, firmware, and driver versions from the
[Ascend compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md).
`torch_npu` is optional and is not installed by this package. Spectral models use
NPU-specific STFT/ISTFT helpers; CPU, CUDA, and MPS retain their native paths.

For recurrent models, enable the CPU fallback after importing `torch_npu`:

```python
import torch
from pymss_core.npu_rnn import install_npu_rnn_fallback

install_npu_rnn_fallback()
model.eval()
with torch.inference_mode():
    output = model(audio)
```

The fallback handles NPU RNN/LSTM/GRU inputs only, including packed sequences.
It copies recurrent weights and inputs to CPU for each call, computes low-precision
inputs in float32, and returns results to the input device and dtype. It supports
inference only; NPU training with this fallback raises an error. CPU/CUDA recurrent
execution and autograd remain native. `pymss` enables the fallback automatically
when selecting NPU.

## Public API

```python
from pymss_core import (
    clear_model_runtime_caches,
    get_model_from_config,
    load_config,
    load_model_weights,
)

model, config = get_model_from_config("bs_roformer", "config.yaml")
load_model_weights(model, "model.ckpt", model_type="bs_roformer", strict=True)

model.eval()
```

- Use `get_model_from_config("auto", "config.yaml")` to detect the architecture from YAML. `detect_model_type(config)` exposes the same detection for an already loaded configuration. Unknown or conflicting architectures raise `ModelTypeDetectionError` (a `RuntimeError` subclass); an explicit model type overrides detection.
- `bs_roformer` also loads BS PolarFormer checkpoints when the matching YAML sets `model.use_pope: true`.
Starting in 0.1.20, `MelBandRoformer` supports the following optional settings with `auto` or `mel_band_roformer`. Omit them to keep the original architecture.

| Settings | Effect |
| --- | --- |
| `pool`, `merged_bands_from`, `detail` | Pool time frames, merge pairs of high bands, or restore detail per layer. The merged range must contain an even number of bands. |
| `time_window`, `time_heads`, `band_map`, `ff_hidden` | Set local attention windows, time heads, band mapping, and feed-forward widths. Per-layer lists must match `depth`. |
| `mask_rank`, `mask_hidden`, `mask_pool` | Control low-rank projection, mask width, or time pooling for mask estimation independently of vocal splitting. |
| `split_hidden` | Omit for ordinary masks. Zero reuses the input to the primary output projection. A positive width adds an independent hidden layer. Requires `num_stems=1`. |

- With the matching configuration and weights for `mel_band_roformer_duality_kara2_student`, `model(audio)` returns vocals, backing, lead and instrumental in order. `model.separate(audio)` returns the same waveforms keyed by `vocals`, `backing`, `lead` and `instrumental`.
- On Apple Silicon, call `model.eval().set_mps_model_backend("mlx_full", "float32")` to enable native MLX. For this model, `model.mlx_forward_mx(audio)` takes an MLX array shaped `(batch, 2, samples)` and returns `(batch, 4, 2, samples)`.

After inference has finished, clear model-owned derived caches before releasing the model:

```python
clear_model_runtime_caches(model)
```

Cleanup preserves parameters and registered buffers. It calls module-owned `clear_runtime_cache()` hooks and releases known inference-cache references. If a hook fails, cleanup continues through the remaining modules before re-raising the first error.

Process-wide shared MLX caches, including overlap-add indices and Hann windows, and backend allocator caches are managed separately. They are outside the scope of this model-level cleanup.

## Package Boundary

Included:

- YAML config loading with `AttrDict`
- PyTorch model definitions under `pymss_core.modules`
- Optional MLX backend implementations for supported model forward paths
- Model factory: `get_model_from_config(model_type, config_path)`
- Checkpoint helpers for common MSS checkpoint containers
- Cleanup for model-owned inference caches
- Small model-internal DSP math needed to construct model structures
- VR network structures and VR model parameter JSON files

Excluded:

- Audio file decoding/encoding
- Resampling, preprocessing, and full inference DSP pipelines
- Tensor-level chunked demixing runtime
- Model catalog, aliases, downloads, and model-file cache management
- CLI, server, WebUI, and endpoint schemas
- Dataset, augmentation, loss, metrics, and trainer code
- Any default dependency on MLX, Librosa, tqdm, Lightning, FastAPI, Uvicorn,
  PyAV, WandB, or training extras

## Repository Roles

```text
pymss-core
  shared model/config/checkpoint layer

pymss
  user-facing inference package built on pymss-core, with audio I/O and demix

pymsst
  training package built on pymss-core, with training data/loss/runtime code
```
