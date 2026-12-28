---
name: fastophys-run
description: Launch, tune or resume a fastophys (formerly masknmf) pipeline on two-photon calcium, one-photon calcium, voltage, glutamate or widefield movies. Use when choosing cell_radius, block size, detrender, min_brightness, merge or refit settings, when changing one setting of an earlier run, when a run ends out of memory, or when an old masknmf run has to be reproduced.
---

# Running fastophys

Defaults and traps were read at commit `9b0f0a6` (0.1.0). `fastophys params --pipeline <slug>` prints the defaults of the
installed version; it wins over this file.

## Launching

    fastophys run <movie> --pipeline two-photon-calcium --frame-rate 30 --cell-radius 7

```python
import fastophys as fo

pipeline = fo.TwoPhotonCalciumPipeline(output_folder=dir_save, compress_config=fo.CompressDenoiseConfig(max_components=30))
pipeline.cell_radius = 7
dir_run = pipeline.run(fo.io.load_movie(filepath_movie), frame_rate=30)
```

- The run folder `<timestamp>_<slug>/` holds `results.hdf5`, `config.json` and a log.
- Pass `run` arguments by keyword. Their order differs between pipelines and has changed between versions.
- Check which package a script gets with `print(fo.__file__)`. An environment can hold `masknmf` and `fastophys` side by side.

| data | pipeline | slug | registration | compression blocks | demixing passes | `min_brightness` |
|---|---|---|---|---|---|---|
| two-photon calcium | `TwoPhotonCalciumPipeline` | `two-photon-calcium` | piecewise rigid, 50 px patches | 32 px | 2 filtered, 3 unfiltered | 1 |
| one-photon calcium | `OnePhotonCalciumPipeline` | `one-photon-calcium` | piecewise rigid, 100 px patches | 32 px | 2 filtered, 3 unfiltered | 0.5 |
| voltage, cultures | `OnePhotonCulturePipeline` | `one-photon-culture` | gradient | 32 px | 2, then a refit on every frame | 1, 0 in the refit |
| glutamate at spines | `GlutamateCalciumSpinePipeline` | `glutamate-calcium-spine` | rigid | 10 px | 2, then the dendrite and the calcium channel | 0 |
| widefield | `WidefieldSinglechannelPipeline` | `widefield-singlechannel` | rigid | 32 px | none | |

- Skip registration (`motion_correct_config="skip"`) for a movie that is already registered or simulated without motion.
- `frame_rate` sets the detrending windows. A wrong rate gives the wrong windows; only a rate too low for the shortest window raises.

## Settings worth changing

Set what describes the recording. Change the rest one at a time, against a run that shares its compression.

| setting | rule |
|---|---|
| `cell_radius` | the soma radius in px, measured on the mean image; 20 for dendritic data |
| `temporal_avg_factor` | 1 whenever the denoiser is on. Averaging shares noise between frames, and the denoiser keeps shared noise |
| `spatial_avg_factor` | 1. Averaging pixels correlates neighbours that should be independent |
| `CompressDenoiseConfig` | keep the denoiser; it gives most of the gain in signal to noise |
| `block_sizes` | 32 px. Small blocks add components that fit noise |
| `max_consecutive_failures` | 1 by default. 3 keeps more weak signal in each block, at the cost of memory; use it for voltage with dim cells |
| `min_brightness` | deletes whole signals below it, so it sets the count. Report it. Lower it when a run ends with no signals |
| `mad_correlation_threshold`, last pass | lower finds dimmer cells and adds false positives faster |
| `support_threshold`, second value | the share of its peak correlation a pixel needs to join a signal; lower gives larger masks |
| `merge_threshold`, `merge_overlap_threshold` | high values in both leave copies of one cell apart; low values join neighbours |
| `final_refit_radius`, `final_refit_iters` | off by default. It grows every mask with no correlation test: it recovers clipped cells and inflates masks when the radius is large for the cell |
| `carry_background` | on, it removes scattered dim masks between passes |
| piecewise rigid | right when parts of the field move apart. Without such motion it adds estimation noise and can split long processes. Never for glutamate line scans |

- Leave `max_deviation_rigid` alone when masks look split: the estimated shifts grow to whatever limit is set.
- Tune on one recording, freeze, then test on others. A setting tuned on a simulation does not carry over to real data.
- Before a sweep, list the variants and the time, and wait for a yes.

## Detrending

- A slow drift correlates every pixel, and one signal then covers the field. Detrend at compression, not only in the demixing configs.
- The two-photon, one-photon and culture pipelines **ignore `compress_config.detrender`** and build their own from `frame_rate`.
  `config.json` still says `detrender: null`, so keep the launch script and the log.
- Glutamate uses `compress_config.detrender` when it is given.
- `InitConfig.detrender` and `NMFConfig.detrender` are used when set and filled in when `None`.
- The default is a spline with knots 10 to 25 s apart. It removes real responses that last longer than its window.
- For slow responses or plain photobleaching, write a `SplineDetrenderBase` subclass that only decays, and replace the builder:

```python
pipeline.spline_detrender = make_bleaching_detrender  ## called as (num_frames, frame_rate, window_seconds=..., knot_seconds=..., sigma_seconds=...)
```

## Resuming

    fastophys run <movie> --pipeline two-photon-calcium --frame-rate 30 --resume <run>/results.hdf5 --compress-kind skip

| you want | pass |
|---|---|
| the earlier registration | `resume=<results.hdf5>` |
| its compression as well | `compress_config="skip"` in the constructor |
| one changed setting | that config in the constructor, or the property `cell_radius`, `min_brightness` or `denoiser` |

- Every config that was not given comes from the earlier run's `config.json`.
- **Editing `pipeline.compress_config.x` after construction does not count as given**, and the resumed run replaces it.
- `good_frames` must equal the earlier run's.
- `remove_intermediates=True` makes the compression impossible to reuse and saves almost no space.
- `config.json` stores absolute movie paths. After moving data, pass the movie again.

## Reproducing an old run

- Read the commit, then `configs`, in the run's `config.json`. Files from before the rename say `masknmf_version`.
- Defaults changed since: blocks went from 20 to 32 px, two-photon registration from rigid to piecewise rigid, one-photon passes
  and thresholds changed, and glutamate gained a detrender and `temporal_avg_factor` 1.
- Install the old commit to get the old result. New code with old settings still differs, because the ring-model passes changed.
- Compression has no seed. Two runs of one config differ by a few percent of signals, so a small change in count is no result.

## Memory and queues

| failure | do |
|---|---|
| GPU out of memory in compression | check `nvidia-smi` for another process first; then `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `tile_device="cpu"`, or a lower `--device-memory-gb` |
| the same with registration skipped | the whole field became one tile; set `--host-memory-gb` |
| GPU out of memory in the denoiser on a very long movie | training holds the full component matrix; pass pretrained weights with `--denoiser` |
| GPU out of memory in `update_signals` | its `frame_batch_size` default is 5000; pass 50 |

- Run one GPU job at a time. Parallel demixing runs take as long as a queue.
- In a queue, let one failure pass: no `set -e`, one systemd unit per run, and `MemorySwapMax=0` beside `MemoryMax`.
- Report an out-of-memory failure as a result, with what else held the GPU.
