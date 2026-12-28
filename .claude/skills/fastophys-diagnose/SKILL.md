---
name: fastophys-diagnose
description: Find out why a fastophys (formerly masknmf) result looks wrong. Use when cells are missing, masks are hollow, split, speckled, striped, too large or merged, one signal covers the field, the residual still shows cells, the background looks flat, a run ends with no signals, or two runs give different counts.
---

# Diagnosing a fastophys result

Work from the stored results first. A rerun is the last step, and only after the user says yes to it.

1. Open the raw movie, the compressed movie and the raw residual on one grey scale.
2. Find the stage that lost the signal: registration, compression, seeding, or merging and deletion.
3. Check the settings that ran in `config.json` and the log, never from memory.
4. Name the cause, and say if it was tested or is suspected.

## Symptoms

| symptom | likely cause | check |
|---|---|---|
| hollow somata, their centres in the background | ring smaller than the soma | `ring_radius` in `config.json` against the soma diameter; set `cell_radius` |
| one signal covers the whole field or dendrite | bleaching correlates every seed | its trace against frame number; detrend at compression |
| one process cut into bands | motion left by rigid registration | a piecewise-rigid run of the same movie |
| one process cut into pieces under piecewise rigid | patches estimating noise | a rigid run of the same movie |
| large smooth masks | the final refit; it has no correlation test | median mask size with `final_refit_radius` 0 |
| many dim, scattered masks | background left between passes | `carry_background` on; a higher `min_brightness` |
| striped masks | row noise in the camera or detector | noise correlation along rows against columns in the registered movie |
| checkerboard masks | bidirectional scan, each line smeared the other way | even and odd lines apart; a row filter that is the same for both makes it worse |
| signals along the edge | pixels that left the field during motion | raise `exclude_border_radius` to the largest shift |
| dark bands at the edge, first seconds only | movement at the start | drop those frames with `good_frames` |
| many false positives in a moving recording | registration error | fix the shifts before touching the demixing settings |
| two cells in one mask | they overlap closely and were seeded as one | two different event shapes in one trace |
| two signals of one cell | the merge test failed | next section |
| no signals at all | `min_brightness` above every signal, or a movie too dim | lower `min_brightness`; the cutoff climbs from 0 to it over the iterations and is logged at `--log-level debug` |
| background panel is flat | noise units, or the trend left out | `rescale`, `trend_array` |
| a changed setting did nothing | edited after construction and overwritten on resume, or `compress_config.detrender` | `fastophys-run`, Resuming and Detrending |
| count differs on a rerun | compression has no seed | settings compared within one compression |

## A missing cell

| test | if it fails |
|---|---|
| its pixels' mean shows events in the registered movie | there is no cell to find |
| the same mean in the compressed movie shows them | compression lost it: raise `max_consecutive_failures`, check the block size |
| the residual correlation image has a spot there | the signal is in another mask or in the background |
| the spot is above `mad_correlation_threshold` in the first unfiltered pass | seeding missed it: lower the threshold in a last pass only |
| seeding with its own mask keeps the cell | merging, `min_brightness` or `deletion_threshold` removed it |

- Closely overlapping cells are the most common loss. They share one mask, and no threshold separates them.
- The residual correlation image the viewer computes can be brighter than the one seeding used, because seeding detrends first.

## Two signals that do not merge

- The merge compares areas, never traces. For each signal it takes the pixels correlated above `merge_threshold` with that signal.
- The shared part must exceed `merge_overlap_threshold` of both areas. A small piece on a large cell fails on the large side.
- Look at both `standard_correlation_images`. Two similar traces are no reason to expect a merge.

## Judging a result

- Oversplit: does each signal have at least one event that its neighbours lack?
- Overmerged: do all events of a signal have the same shape in space?
- A lower correlation between neighbours is no proof of better demixing. Deleting real signal lowers it too.
- Compare residuals with their correlation images. The size of the residual is mostly noise.
- A signal no other method found is a difference. The raw movie or a ground truth decides if it is a cell.
