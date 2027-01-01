---
name: fastophys-results
description: Load and read a fastophys (formerly masknmf) results.hdf5 correctly, in Python or in the viewer. Use when reading traces, footprints, background or residuals from a run, choosing between raw and denoised traces, converting to raw units, comparing frame counts, editing or merging signals after a run, opening results from another pipeline, or running the viewer over ssh.
---

# Reading fastophys results

```python
import fastophys as fo

results = fo.DemixingResults.from_hdf5(filepath_results, device="cpu")
opened = fo.io.OpenedResults.open(filepath_results, raw=filepath_movie)  ## opened.results, .registered, .shifts, .template
```

## Traces and footprints

| attribute | shape | content |
|---|---|---|
| `temporal_demixed` | (frames, signals) | denoised trace, in noise units |
| `temporal_demixed_raw` | (frames, signals) | fitted to the registered movie, not denoised; `None` when the run had no movie |
| `spatial_demixed` | sparse (pixels, signals) | footprint in noise units |
| `spatial_demixed_raw` | sparse (pixels, signals) | the same times `noise_variance_image`, so that times `temporal_demixed_raw` it gives raw units |

- Pixel index is `row * width + column`. CaImAn stores column by column; reorder before comparing.
- `temporal_demixed_raw` keeps each trace's baseline on purpose.
- Use raw traces for numbers and for comparing methods. Use denoised traces to show or find events, and say which one is drawn.

## Movies

| array | content |
|---|---|
| `compression_array` | compressed movie |
| `signals_array` | footprints times traces |
| `fluctuating_background_array` | ring-model background, without the trend |
| `trend_array` | what the detrender removed. Slow neuropil and bleaching sit here |
| `static_background_array` | constant per pixel |
| `demixed_residual_array` | compressed minus background, signals and static |
| `raw_residual_array` | registered minus signals and background, in raw units |

- Every array is in noise units until its own `rescale` is `True`.
- `results.rescale = True` raises `AttributeError` when `multiunit_background_array` is `None`, which is the usual case. Set it per array:

```python
for array in (results.compression_array, results.signals_array, results.fluctuating_background_array, results.static_background_array):
    array.rescale = True
```

- `raw_residual_array` is `None` until the registered movie is set: `results.motion_corrected_array = opened.registered`.
- It holds a static image, because the raw traces keep their baseline. Remove each pixel's mean over frames before showing it.
- On a bleaching movie it also holds the bleaching. Subtract the trend first.
- Leaving out `trend_array` makes the background look flat and the comparison unfair to fastophys.

## Frames

- With `good_frames`, the demixing results cover every frame of the raw movie, with zeros at the dropped ones. A registered export
  or the `CompressionArray` group can hold the kept frames only.
- Compare the lengths before indexing one with the frames of the other. A mismatch shows a wrong frame and raises nothing.
- Skip the zero frames when choosing contrast or taking a maximum projection.

## Which residual

- Say every time whether a residual is raw (from the registered movie) or demixing (from the compressed movie).
- `global_residual_correlation_image` is the local correlation image of the demixing residual. The raw version is
  `raw_residual_correlation_image`, stored only with `compute_raw_correlation=True`.
- An empty residual means the signal was extracted. It does not show that signals were assigned to the right cells.

## Other pipelines

`fo.io.OpenedResults.open` and `fastophys view` also take a suite2p plane folder, a CaImAn CNMF file, a GIAnT run, ALI and miniALI.
The adapters in `fastophys/demixing/_adapters/` define each method's signals, background and residual. Use them; do not write a second definition.

| adapter | trap |
|---|---|
| suite2p | the residual needs `data.bin` and `ops.npy`; every ROI is shown, whatever `iscell` says |
| CaImAn | background and residual need the movie and a ring-model fit |
| GIAnT | saves no background, so there is no residual |

## Editing signals

- `update_signals(results, masks=..., drop=..., merge_indices=[[1, 3]], nmf_config=..., frame_batch_size=50)` refits every signal, not only the edited ones.
- It also merges and deletes on its own. To get only the edits you ask for, pass `NMFConfig(maxiter=40, update_frequency=45, min_brightness=None)`.
- It returns no raw traces; recompute them.
- To demix with fixed masks: `SignalDemixer.initialize_signals(is_custom=True, spatial_footprints=...)`, then `demix` with `update_frequency` above `maxiter`.
- `SignalDemixer.demix()` called directly has other defaults than `NMFConfig`. Pass the config's values.
- Tracking across sessions refers to signals by position. Curate first, then track.

## Viewer

| task | command |
|---|---|
| open a run | `fastophys view <run>/results.hdf5` |
| with the raw movie | `fastophys view <run>/results.hdf5 --raw <movie>` |
| over ssh | `RENDERCANVAS_BACKEND=http fastophys view ...`, then `ssh -L 60649:localhost:60649 <host>` |
| in a browser | `fastophys serve <folder>` on port 8810 |

- Without the http backend, ssh makes the viewer draw in terminal characters and crash on its panel sizes.
- The http page opens too small and stays blank until its corner is dragged larger.
- `serve` has no login and unpickles every `stat.npy` it lists. Keep it on localhost, on folders you trust.
- Each file open in `serve` is its own process with 2 to 3 GB of RAM. Stop the finished ones.
