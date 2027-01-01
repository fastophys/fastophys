---
name: fastophys-figures
description: Plot the cells of a FastOphys (formerly masknmf) run - filled masks, their opacity, gamma and brightness scale, the final-refit trim, colours, the image underneath, traces and residual images. Use whenever fastophys footprints, ROIs, signals or traces are drawn in a figure.
---

# Plotting FastOphys cells

`plot_cells.py` beside this file draws a run:

    python plot_cells.py <run>/results.hdf5 --filepath_image <image.npy> --filepath_save cells.png

```python
cells = plot_cells.load_cells(filepath_results=filepath_results)
footprints = plot_cells.trim_refit(footprints=cells["footprints"], shape=image.shape)  ## only when the refit ran
plot_cells.draw_cells(ax=ax, image=image, footprints=footprints, traces=cells["traces"])
```

It draws every cell and filters nothing.

## Masks

| setting | value |
|---|---|
| brightness | **signal peak**: footprint in raw units times the trace's maximum, over the brightest cell in the field (`by_peak=True` with `peaks`) |
| opacity | 0.7 |
| gamma | 0.5, applied before the opacity: `alpha = 0.7 * weight ** 0.5` |
| fill | filled, no outlines |
| final refit | when it ran, take 4 px off each mask |

- **Never scale a mask to its own peak** (`by_peak=False`, or `peaks` left out). It draws dim and speckled signals as strongly as bright cells.
- Raw units are `spatial_demixed` times `results.normalizer`.
- `FootprintSet` drops pixels under 10% of a mask's peak and closes gaps of up to 2 px. Drawing `spatial_demixed` directly shows
  halos and checkerboards that the viewer hides.
- Each panel or method is scaled to its own brightest cell. Say so when two are compared.

## The final refit widens every mask

The refit adds a square of `final_refit_radius` px around each mask, with no correlation test.

- It ran when `final_refit_radius` and `final_refit_iters` of the last pass in `config.json` are both above 0.
- When it ran, trim 4 px with `trim_refit`, or the radius itself when it is smaller. With a larger radius, still trim 4: more cuts into the cells.
- Trim for drawing only. Sizes, matching and traces use the stored footprints.
- A narrow cell can vanish. Report how many are empty after trimming, and say in the legend that the masks are trimmed.

## Colours and background

- Neighbours differ in hue, so two cells never read as one (`choose_colors_distinct`).
- Two methods side by side: give a matched pair one colour.
- One-photon: draw on the local correlation image of the registered movie, after detrending and a cell-sized filter.
- Two-photon: draw on the maximum projection of the denoised movie minus its mean.
- Never draw on one frame, which shows only the cells active in it. A mean image shows a soma as a dark nucleus.
- Take the grey limits from the pixels inside the lens or field, and show the image without masks beside it.

## Which cells

- Name every filter, its cutoff and the number of cells it hides, before drawing. Two methods get the same filter.
- Do not hide large, dim or speckled cells unasked. Signal peak already draws them faint.

## Traces and residuals

- Draw `temporal_demixed_raw` in grey under the denoised `temporal_demixed` in the cell's colour. Numbers come from the raw trace.
- Use scale bars with units, never axes or ticks.
- Number the cells 1, 2, 3 on the image and beside their traces.
- Say if a residual comes from the raw movie or the compressed one. Draw its local correlation image with one upper limit for every method.
