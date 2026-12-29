"""
Pixel mask editor: imgui contents that threshold the mean and temporal SD images of a movie, clean the result, take
brush edits, and save a boolean (height, width) .npy that is True on the pixels a pipeline uses.

The editor draws into any imgui frame whose renderer is wgpu's ``ImguiRenderer``: the launcher opens it as a page
from the pixel mask row and fills in the saved path, in its own window or served to a browser, and ``fastophys mask
movie.tif`` opens it in a window of its own (``fastophys.launcher.run_mask_editor``). The mask functions are plain numpy
and need no window.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.ndimage
import torch
from imgui_bundle import hello_imgui, imgui

from fastophys.io import load_movie
from fastophys.motion_correction.moco_preprocessing import dilate_saturation_mask
from fastophys.pipelines.subcellular.glutamate_calcium_spines import otsu_threshold
from fastophys.visualization.image_editor import COLOR_REMOVED as COLOR_MASKED
from fastophys.visualization.image_editor import ImageEditor, tint


NAMES_IMAGE = ("mean", "sd")
LABELS_IMAGE = {"mean": "Mean", "sd": "Temporal SD"}


@dataclass
class MaskParams:
    """Settings of the automatic mask. Ranges are percentiles of the smoothed image; pixels inside are kept."""

    sigma: float = 1.0
    use_mean: bool = True
    range_mean: tuple[float, float] = (20.0, 100.0)
    use_sd: bool = False
    range_sd: tuple[float, float] = (20.0, 100.0)
    min_region: int = 0
    grow: int = 0


def sample_frames(movie, num_frames: int) -> np.ndarray:
    """
    Evenly spaced frames of a movie.

    Parameters
    ----------
    movie : ArrayLike
        Shape (frames, height, width).
    num_frames : int
        Upper bound on the frames read.

    Returns
    -------
    np.ndarray
        float32, shape (min(num_frames, frames), height, width).
    """
    indices = np.unique(np.linspace(0, movie.shape[0] - 1, min(num_frames, movie.shape[0])).astype(np.int64))
    frames = movie[indices]
    if isinstance(frames, torch.Tensor):
        frames = frames.cpu().numpy()
    return np.asarray(frames, dtype=np.float32)


def summary_images(frames: np.ndarray) -> dict[str, np.ndarray]:
    """The mean and temporal SD images of frames, shape (frames, height, width), keyed "mean" and "sd"."""
    return {"mean": frames.mean(axis=0), "sd": frames.std(axis=0)}


def percentile_range_mask(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """True where image lies between its low and high percentiles, inclusive."""
    value_low, value_high = np.percentile(image, [low, high])
    return (image >= value_low) & (image <= value_high)


def otsu_percentile(image: np.ndarray) -> float:
    """The percentile of image at which Otsu's threshold falls."""
    return 100.0 * float(1.0 - otsu_threshold(image).mean())


def drop_small_regions(mask: np.ndarray, min_region: int) -> np.ndarray:
    """mask, boolean of shape (height, width), without its 4-connected regions of fewer than min_region pixels."""
    labels, _ = scipy.ndimage.label(mask)
    sizes = np.bincount(labels.reshape(-1))
    return mask & (sizes[labels] >= min_region)


def clean_mask(keep: np.ndarray, min_region: int, grow: int) -> np.ndarray:
    """
    Remove small regions from a mask, then grow or shrink the masked area.

    Parameters
    ----------
    keep : np.ndarray
        Boolean, shape (height, width). True on kept pixels.
    min_region : int
        Kept and masked regions with fewer pixels than this join their surroundings. 0 leaves all.
    grow : int
        Radius in pixels by which the masked area grows (positive) or shrinks (negative).

    Returns
    -------
    np.ndarray
        Boolean, shape (height, width).
    """
    if min_region > 0:
        keep = drop_small_regions(mask=keep, min_region=min_region)
        keep = ~drop_small_regions(mask=~keep, min_region=min_region)
    if grow > 0:
        keep = ~dilate_saturation_mask(~keep, expansion_value=grow)
    if grow < 0:
        keep = dilate_saturation_mask(keep, expansion_value=-grow)
    return keep


def compute_mask(images: dict[str, np.ndarray], params: MaskParams) -> np.ndarray:
    """
    The automatic mask of a recording.

    Parameters
    ----------
    images : dict[str, np.ndarray]
        The smoothed "mean" and "sd" images, each shape (height, width).
    params : MaskParams

    Returns
    -------
    np.ndarray
        Boolean, shape (height, width). True on kept pixels.
    """
    keep = np.ones(images["mean"].shape, dtype=bool)
    if params.use_mean:
        keep &= percentile_range_mask(image=images["mean"], low=params.range_mean[0], high=params.range_mean[1])
    if params.use_sd:
        keep &= percentile_range_mask(image=images["sd"], low=params.range_sd[0], high=params.range_sd[1])
    return clean_mask(keep=keep, min_region=params.min_region, grow=params.grow)


def paint_disk(target: np.ndarray, row: float, col: float, radius: float, value: int) -> None:
    """Set a disk of target, shape (height, width), to value in place."""
    rows, cols = np.ogrid[: target.shape[0], : target.shape[1]]
    target[(rows - row) ** 2 + (cols - col) ** 2 <= radius**2] = value


def apply_brush(keep: np.ndarray, brush: np.ndarray) -> np.ndarray:
    """keep with the brush edits on top: brush is 1 where painted masked, 2 where painted kept, 0 elsewhere."""
    return (keep & (brush != 1)) | (brush == 2)


def compose_rgb(image: np.ndarray, keep: np.ndarray, opacity: float) -> np.ndarray:
    """
    A greyscale image with the masked pixels tinted red.

    Parameters
    ----------
    image : np.ndarray
        Shape (height, width).
    keep : np.ndarray
        Boolean, shape (height, width). False pixels are tinted.
    opacity : float
        0 shows the image alone, 1 solid red.

    Returns
    -------
    np.ndarray
        uint8, shape (height, width, 3).
    """
    return tint(image=image, color=COLOR_MASKED, alpha=opacity * ~keep)


def load_images(filepath_movie: str, dataset: str | None = None, num_frames: int = 400) -> dict[str, np.ndarray]:
    """
    The mean and temporal SD images of a movie, from evenly spaced frames.

    Parameters
    ----------
    filepath_movie : str
        Anything ``fastophys.io.load_movie`` reads.
    dataset : str, optional
        The dataset holding the movie in an hdf5 file.
    num_frames : int
        Upper bound on the frames read.

    Returns
    -------
    dict[str, np.ndarray]
        "mean" and "sd", each shape (height, width).
    """
    return summary_images(frames=sample_frames(movie=load_movie(filepath_movie, dataset), num_frames=num_frames))


class PixelMaskEditor(ImageEditor):
    """The editor's state and its contents, drawn into the current imgui window."""

    def __init__(self, images: dict[str, np.ndarray], filepath_out: str, backend=None):
        """
        Parameters
        ----------
        images : dict[str, np.ndarray]
            The "mean" and "sd" images, each shape (height, width).
        filepath_out : str
            Where Apply saves the mask.
        backend : wgpu.utils.imgui.ImguiWgpuBackend, optional
            The backend of the renderer drawing the editor; the image texture is made on it at the first frame.
        """
        super().__init__(images=images, labels=LABELS_IMAGE, opacity=0.55, backend=backend)
        self.filepath_out = filepath_out
        self.params = MaskParams()
        self.sigma_smoothed = None
        self.images_smoothed = images
        self.brush = np.zeros(images["mean"].shape, dtype=np.uint8)
        self.keep = np.ones(images["mean"].shape, dtype=bool)
        self.brush_on = False
        self.brush_radius = 6.0
        self.applied = False

    def compose(self, opacity: float) -> np.ndarray:
        """Recompute the mask and draw it over the image shown."""
        if self.sigma_smoothed != self.params.sigma:
            self.images_smoothed = {
                name: scipy.ndimage.gaussian_filter(image, sigma=self.params.sigma) if self.params.sigma > 0 else image
                for name, image in self.images.items()
            }
            self.sigma_smoothed = self.params.sigma
        self.keep = apply_brush(keep=compute_mask(images=self.images_smoothed, params=self.params), brush=self.brush)
        return compose_rgb(image=self.images[self.shown], keep=self.keep, opacity=opacity)

    def close(self, applied: bool) -> None:
        """Save the mask when applied and mark the editor closed; the host calls release once the frame is drawn."""
        if applied:
            self.save()
        self.applied = applied
        self.closed = True

    def save(self) -> None:
        """Write the mask to filepath_out."""
        Path(self.filepath_out).parent.mkdir(parents=True, exist_ok=True)
        np.save(self.filepath_out, self.keep)

    def draw_range(self, name: str) -> None:
        """A checkbox, percentile range and Otsu button for one image."""
        used = getattr(self.params, f"use_{name}")
        low, high = getattr(self.params, f"range_{name}")
        changed_used, used = imgui.checkbox(f"{LABELS_IMAGE[name]} percentile range", used)
        imgui.begin_disabled(not used)
        imgui.set_next_item_width(-hello_imgui.em_size(4.5))
        changed_range, low, high = imgui.drag_float_range2(
            f"##range_{name}", low, high, 0.2, 0.0, 100.0, "%.1f", "%.1f", imgui.SliderFlags_.always_clamp
        )
        imgui.same_line(0, imgui.get_style().item_inner_spacing.x)
        if imgui.button(f"Otsu##{name}", imgui.ImVec2(-imgui.FLT_MIN, 0)):
            low, high, changed_range = otsu_percentile(image=self.images_smoothed[name]), 100.0, True
        if imgui.is_item_hovered():
            imgui.set_tooltip("Keep the pixels above Otsu's threshold")
        imgui.end_disabled()
        if changed_used or changed_range:
            setattr(self.params, f"use_{name}", used)
            setattr(self.params, f"range_{name}", (low, high))
            self.dirty = True

    def draw_controls(self) -> None:
        """The settings panel."""
        params = self.params
        imgui.push_item_width(-hello_imgui.em_size(7.5))

        imgui.separator_text("Threshold")
        changed, params.sigma = imgui.slider_float("smoothing (px)", params.sigma, 0.0, 10.0, "%.1f")
        self.dirty |= changed
        for name in NAMES_IMAGE:
            self.draw_range(name=name)

        imgui.separator_text("Cleanup")
        changed, params.min_region = imgui.slider_int("min region (px)", params.min_region, 0, 2000)
        self.dirty |= changed
        changed, params.grow = imgui.slider_int("grow mask (px)", params.grow, -10, 10)
        self.dirty |= changed

        imgui.separator_text("Brush")
        _, self.brush_on = imgui.checkbox("Brush (B)", self.brush_on)
        if imgui.is_key_pressed(imgui.Key.b) and not imgui.get_io().want_text_input:
            self.brush_on = not self.brush_on
        _, self.brush_radius = imgui.slider_float("radius (px)", self.brush_radius, 1.0, 50.0, "%.0f")
        imgui.text_disabled("left drag masks, right drag keeps" if self.brush_on else "B or the box turns the brush on")
        imgui.begin_disabled(not self.brush.any())
        if imgui.button("Clear brush edits"):
            self.brush[:] = 0
            self.dirty = True
        imgui.end_disabled()

        self.draw_display()
        imgui.pop_item_width()

        imgui.separator_text("Mask")
        num_masked = int(self.keep.size - self.keep.sum())
        imgui.text_colored(imgui.ImVec4(1.0, 0.35, 0.35, 1.0), f"{100.0 * num_masked / self.keep.size:.1f}% masked")
        imgui.text_disabled(f"{num_masked:,} of {self.keep.size:,} px; red pixels are left out")

        applied, cancelled = self.draw_footer(text=Path(self.filepath_out).name, hint=self.filepath_out, labels=("Apply", "Cancel"))
        if applied or cancelled:
            self.close(applied=applied)

    def draw_on_image(self, corner: imgui.ImVec2, size: imgui.ImVec2, scale: float) -> None:
        """The brush and its strokes."""
        # a button over the image owns the drag, so the stroke goes on when the pointer leaves the image's hover
        imgui.set_cursor_screen_pos(corner)
        imgui.invisible_button("##brush", size, imgui.ButtonFlags_.mouse_button_left | imgui.ButtonFlags_.mouse_button_right)
        if not (self.brush_on and (imgui.is_item_hovered() or imgui.is_item_active())):
            return
        mouse = imgui.get_mouse_pos()
        imgui.get_foreground_draw_list().add_circle(
            mouse, self.brush_radius * scale, imgui.get_color_u32(imgui.ImVec4(1.0, 1.0, 1.0, 0.9))
        )
        value = 1 if imgui.is_mouse_down(imgui.MouseButton_.left) else 2 if imgui.is_mouse_down(imgui.MouseButton_.right) else 0
        if value != 0:
            # pixel centres sit at integer positions, so the pixel under the pointer is the one rounding gives
            col, row = (mouse.x - corner.x) / scale - 0.5, (mouse.y - corner.y) / scale - 0.5
            paint_disk(target=self.brush, row=row, col=col, radius=self.brush_radius, value=value)
            self.dirty = True


def default_mask_path(filepath_movie: str) -> str:
    """The mask file beside a movie: <movie name>_pixel_mask.npy."""
    path = Path(filepath_movie).expanduser()
    return str(path.with_name(path.stem + "_pixel_mask.npy"))
