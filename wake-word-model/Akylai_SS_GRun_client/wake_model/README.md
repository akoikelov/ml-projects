# wake_model

Wake‑word detection model for the AkylAI smart speaker. This module provides a compact CRNN that estimates the probability that the current audio window contains the wake word. It is designed for low‑latency CPU inference at 16 kHz.

## Contents
- `model.py` — model architecture, mel front‑end, checkpoint loading, and the high‑level inference function `get_proba(audio)`.
- `wake.py` — simple demo script that opens the microphone and prints the wake probability until it crosses a threshold.
- `akylay_kws_V_1.pth` — trained model weights (PyTorch `state_dict`).
- `__init__.py` — package init (empty).

## Architecture
- Front‑end: log‑mel spectrogram
  - `sample_rate=16000`
  - `n_fft=400`, `win_length=400`, `hop_length=160` (10 ms hop)
  - `n_mels=40`
- Backbone: CRNN
  - `Conv2d` with `out_channels=8`, `kernel_size=(5,20)`, `stride=(2,8)`; flattened across frequency
  - `GRU` (`hidden_size=32` in the shipped config, `gru_num_layers=2`, `batch_first=True`)
  - Attention over time → `Linear(num_classes=2)`
- Output: logits for two classes (non‑wake, wake) → softmax to probability

See `model.py` for exact details. The key public API is `get_proba`.

## Public API
- `get_proba(audio: torch.Tensor) -> float`
  - Input: 1D tensor, dtype `float32`, sampled at 16 kHz. Length should cover the sliding window used by the app (≈ 13 chunks × 1280 samples ≈ 1.04 s).
  - Pre‑processing: energy normalization to the training target energy, log‑mel extraction.
  - Output: probability in `[0, 1]` that wake is present.

Example (offline tensor):
```python
import torch
from wake_model.model import get_proba

# mono float32 16kHz audio
audio = torch.randn(16000, dtype=torch.float32)
prob = get_proba(audio)
print(prob)
```

## Streaming usage (device)
The device does not run the model per individual small chunk. Instead, it maintains a sliding buffer of the last `WW_BUFFER_SIZE` chunks and evaluates the model when VAD indicates speech.

- App side (`app.py`):
  - `CHUNK=1280` samples at 16 kHz (~80 ms)
  - `WW_BUFFER_SIZE=13` → ~1.04 s window
  - When `vad_prob > THRESHOLD_VAD` (or while the hold counter is active), it concatenates the buffer and calls `get_proba(waveform)`.
  - If `prob >= THRESHOLD_WW` (default `0.95`), the wake scenario is triggered.

## Thresholds and tuning
- `THRESHOLD_WW` (see `config.Config`) controls wake sensitivity vs false triggers. Start at `0.95` and adjust with field data.
- Wake probability depends on energy normalization; avoid feeding extremely quiet or clipped signals.
- For very noisy environments, consider:
  - Increasing VAD threshold to limit evaluations to clearer speech segments
  - Extending `WW_BUFFER_SIZE` slightly (at latency cost)

## Demo script
`wake.py` demonstrates a minimal loop without VAD:
- Opens mic, collects `BUFFER_SIZE=13` chunks
- Concatenates and calls `get_proba`
- Prints probability until threshold is exceeded, then exits

Run:
```bash
python wake_model/wake.py
```

## Checkpoint
- File: `akylay_kws_V_1.pth`
- Loaded via `torch.load(..., map_location='cpu')` and applied to the CRNN in `model.py`.
- If you replace the checkpoint, ensure the architecture in `model.py` matches the trained model.

## Retraining guidance (high level)
- Data: collect positive wake‑word utterances and diverse negatives (speech, noise, music). Balance classes.
- Pre‑processing: 16 kHz mono; compute log‑mel with the same parameters used here to avoid feature mismatch.
- Model: reuse CRNN topology; you may adjust `hidden_size`, convolution stride, or attention.
- Loss/metrics: cross‑entropy; monitor ROC/AUC and operating points aligned to the intended `THRESHOLD_WW`.
- Export: save `state_dict` compatible with `model.py` and validate latency on the device.

## Troubleshooting
- Very low probabilities for real wake words:
  - Check that audio is `float32` at 16 kHz; verify device levels (not muted, not saturated).
  - Ensure the sliding window covers the full keyword duration (tweak `WW_BUFFER_SIZE`).
- Frequent false triggers:
  - Raise `THRESHOLD_WW` or add additional negatives in training.
  - Combine with stricter VAD gating.
- Runtime errors about shapes:
  - Inspect that the input to `get_proba` is 1D and non‑empty; avoid feeding `int16` directly.

## Integration points
- Used by `app.py` within the main listening loop.
- Depends on `torchaudio` for mel features and `torch` for model inference.
- Works together with `VAD_model/vad.py` to gate evaluations and reduce compute. 