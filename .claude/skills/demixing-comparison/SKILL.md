---
name: demixing-comparison
description: Compare FastOphys (formerly masknmf) with suite2p, CNMF-E, minian, GIAnT, ALI or miniALI, or score a method against a simulated ground truth. Use before running another method, matching cells, counting cells, filtering, timing, computing variance explained, or claiming that one method does better than another.
---

# Comparing demixing methods

## Setup

- Every method reads one registered movie with its own registration off. The exceptions are a comparison of registration and an end-to-end run time.
- Use the same frames, region and exclusions for every method.
- Set what describes the recording: frame rate, cell size. Leave thresholds at their defaults, or run a grid and say which setting is shown.
- Read each run's settings from its own files (`config.json`, `ops.npy`, the CaImAn hdf5).

| method | check |
|---|---|
| suite2p | `fs` is the volume rate per plane; `do_registration` 0; a count at the ROI cap is only a lower bound; `diameter` does not affect the default detection |
| CNMF-E | `gSig` is half the width of a cell, `gSiz` 2 x `gSig` + 1. The demo's 3 fits few recordings. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 |
| minian | give it the window sizes for the cells; its background is `min_t Y + opening(M) + b f`, not `b f` alone |
| GIAnT | `sigma_px`, `dXY` and `minPeakDistance` follow the pixel size; `maxshift` 0 turns registration off; it saves no background, so it has no residual |
| ALI, miniALI | give the movie at more than 8 bits; keep the camera's polarity; compare only the frames both methods cover |

## Filters

- Name every filter, its cutoff and how many cells it hides. Never add one silently.
- Give every method the same outside filter. A method's own acceptance step stays on.

## Traces and residuals

- Compare raw traces with raw traces: `temporal_demixed_raw`, CNMF-E `C + YrA`, suite2p `F - r Fneu`, GIAnT `dF_ls`.
- Take each method's signals, background and residual from `fastophys/demixing/_adapters/`. Do not define them again.
- Subtract the same parts from the registered movie for each method, then remove each pixel's mean over frames.
- For CNMF-E, subtract only the components it accepted. Its background is still computed with every fitted component.
- Compare residuals by their local correlation image. The size of a residual is mostly noise.

## Matching

```python
cosine = match_cells.compute_cosine_similarity(footprints_a=a["footprints"], footprints_b=b["footprints"])
pairs = match_cells.match_cells(cosine=cosine, traces_a=a["traces"], traces_b=b["traces"])
```

- `match_cells.py` is beside this file. A pair needs a footprint cosine of at least 0.5 and a trace correlation of at least 0.5.
- CaImAn stores pixels column by column. Reorder them first.
- With every count give both thresholds, `num_before_correlation`, and the median cosine and correlation. Another rule gives another count.
- Match one to one for counts, and many to one to describe split cells.
- Never select pairs by a high trace correlation: that hides the difference being measured.

## Ground truth

- A paired cell is a true positive, a component without a pair a false positive, a cell without a pair a false negative. Give precision and recall.
- State the region and the matching rule. Both change which method scores higher.
- Say when a setting was chosen as the best of a grid on the same simulation.
- To tell a seeding failure from a later loss, seed with the true footprints and no merging or deletion.

## Run times

- An end-to-end time runs from the raw movie to saved results, each method with its own registration.
- Report every repeat, the hardware and the process count, and the detection beside the time.
- An out-of-memory stop is a result. Check first what else held the memory.

## Claims

- An unmatched component is a difference between methods. The raw movie or a ground truth decides if it is a cell.
- Fewer components, or a lower correlation between neighbours, show nothing by themselves.
- Give the number of recordings and repeats. FastOphys is unseeded, so counts vary by a few percent between identical runs.
- Report where the other method does better.
- Variance explained: state the pixels, the traces, whether background and trend count, and the order of components.
