"""
Min brightness picker: a slider over a finished run's signals that shows which ones a demixing with that
``min_brightness`` would keep and which it would delete.

``fastophys view results.hdf5 --brightness-gui`` opens it (``fastophys.launcher.run_brightness_gui``). It reads the
footprints, the traces and two images of the results file on the cpu, not the movie or the compression.
"""

from dataclasses import dataclass

import h5py
import numpy as np
import torch
from imgui_bundle import hello_imgui, imgui

from fastophys.demixing.demixing_utils import brightness_order
from fastophys.io import group_name_demixing, read_nmf_config
from fastophys.visualization.image_editor import COLOR_REMOVED, ImageEditor, tint
from fastophys.visualization.imgui.widgets import draw_min_brightness

COLOR_KEPT = np.array([70.0, 200.0, 255.0], dtype=np.float32)
LABELS_IMAGE = {"mean_image": "Mean", "global_residual_correlation_image": "Residual correlation"}
NUM_BINS = 60


@dataclass
class SignalBrightness:
    """The footprints of a results file, one (pixel, signal, weight) entry per nonzero in pixel order, and their brightness."""

    pixels: np.ndarray
    signals: np.ndarray
    weights: np.ndarray  # each footprint's maximum is 1
    brightness: np.ndarray  # one per signal, in the units of min_brightness
    images: dict[str, np.ndarray]
    min_brightness_run: float | None


def read_brightness(filepath: str, prefix: str = "") -> SignalBrightness:
    """
    The footprints and brightness of every signal in a results file.

    Parameters
    ----------
    filepath : str
        A fastophys results file.
    prefix : str
        The group the demixing results sit under.
    """
    with h5py.File(filepath, "r") as file:
        group = file[f"{prefix}/{group_name_demixing()}"]
        footprints = torch.sparse_coo_tensor(
            indices=group["spatial_demixed/indices"][()],
            values=group["spatial_demixed/values"][()],
            size=tuple(group["spatial_demixed/size"][()]),
        ).coalesce()
        traces = torch.from_numpy(group["temporal_demixed"][()])
        images = {name: group[name][()] for name in LABELS_IMAGE if name in group}
    if footprints.shape[1] == 0:
        raise ValueError(f"{filepath} holds no signals")
    _, brightness = brightness_order(a=footprints.to_sparse_csr(), c=traces)
    pixels, signals = footprints.indices().numpy()
    weights = footprints.values().abs().numpy()
    peaks = np.zeros(footprints.shape[1], dtype=np.float32)
    np.maximum.at(peaks, signals, weights)
    return SignalBrightness(
        pixels=pixels,
        signals=signals,
        weights=weights / np.maximum(peaks[signals], 1e-12),
        brightness=brightness.numpy(),
        images=images,
        min_brightness_run=(read_nmf_config(filepath) or {}).get("min_brightness"),
    )


def compose_rgb(data: SignalBrightness, image: np.ndarray, kept: np.ndarray, opacity: float, show_kept: bool = True) -> np.ndarray:
    """
    The masks over a greyscale image, kept signals blue and deleted ones red; where masks overlap the strongest shows.
    A kept mask fades with the square root of its brightness, a deleted one does not.

    Parameters
    ----------
    data : SignalBrightness
        What ``read_brightness`` returned.
    image : np.ndarray
        Shape (height, width).
    kept : np.ndarray
        Boolean, one per signal.
    opacity : float
        Opacity of a mask at its peak.
    show_kept : bool
        False draws the deleted masks alone.

    Returns
    -------
    np.ndarray
        uint8, shape (height, width, 3).
    """
    scale_kept = kept * show_kept * np.sqrt(data.brightness / max(data.brightness.max(), 1e-12))
    alpha_kept, alpha_deleted = np.zeros(image.size), np.zeros(image.size)
    np.maximum.at(alpha_kept, data.pixels, data.weights * scale_kept[data.signals])
    np.maximum.at(alpha_deleted, data.pixels, data.weights * ~kept[data.signals])
    share_deleted = (alpha_deleted / np.maximum(alpha_kept + alpha_deleted, 1e-12)).reshape(*image.shape, 1)
    return tint(
        image=image,
        color=share_deleted * COLOR_REMOVED + (1.0 - share_deleted) * COLOR_KEPT,
        alpha=opacity * np.maximum(alpha_kept, alpha_deleted).reshape(image.shape),
    )


class BrightnessGui(ImageEditor):
    """The picker's state and its contents, drawn into the current imgui window."""

    def __init__(self, data: SignalBrightness, backend=None):
        """
        Parameters
        ----------
        data : SignalBrightness
            What ``read_brightness`` returned.
        backend : wgpu.utils.imgui.ImguiWgpuBackend, optional
            The backend of the renderer drawing the picker.
        """
        super().__init__(images=data.images, labels=LABELS_IMAGE, opacity=0.7, backend=backend)
        self.data = data
        self.areas = np.bincount(data.signals, minlength=len(data.brightness))
        self.value = float(data.min_brightness_run or 0.0)
        # the slider covers most signals; the box takes values past it
        self.value_max = float(max(5.0, np.ceil(np.percentile(data.brightness, 90))))
        self.counts, _ = np.histogram(np.minimum(data.brightness, self.value_max), bins=NUM_BINS, range=(0.0, self.value_max))
        self.show_kept = True

    @property
    def kept(self) -> np.ndarray:
        """Boolean, one per signal: False where the brightness is under the value."""
        return self.data.brightness >= self.value

    def compose(self, opacity: float) -> np.ndarray:
        """The masks split at the value, over the image shown."""
        return compose_rgb(
            data=self.data, image=self.images[self.shown], kept=self.kept, opacity=opacity, show_kept=self.show_kept
        )

    def signals_at(self, row: int, col: int) -> np.ndarray:
        """Indices of the signals whose footprint covers pixel (row, col), brightest first."""
        pixel = row * self.images[self.shown].shape[1] + col
        first, last = np.searchsorted(self.data.pixels, [pixel, pixel + 1])
        found = self.data.signals[first:last]
        return found[np.argsort(-self.data.brightness[found])]

    def draw_histogram(self, width: float) -> None:
        """Signals per brightness over the slider's range; the last bar holds those past it."""
        height = hello_imgui.em_size(5.0)
        corner = imgui.get_cursor_screen_pos()
        imgui.dummy(imgui.ImVec2(width, height))
        draw_list = imgui.get_window_draw_list()
        width_bar = width / NUM_BINS
        for index, count in enumerate(self.counts):
            is_kept = (index + 0.5) * self.value_max / NUM_BINS >= self.value
            left = corner.x + index * width_bar
            draw_list.add_rect_filled(
                imgui.ImVec2(left, corner.y + height * (1.0 - count / self.counts.max())),
                imgui.ImVec2(left + 0.85 * width_bar, corner.y + height),
                imgui.get_color_u32(imgui.ImVec4(*(COLOR_KEPT if is_kept else COLOR_REMOVED) / 255.0, 1.0)),
            )

    def draw_controls(self) -> None:
        """The settings panel."""
        imgui.separator_text("Min brightness")
        width_box = hello_imgui.em_size(4.5)
        width_slider = imgui.get_content_region_avail().x - width_box - imgui.get_style().item_inner_spacing.x
        self.draw_histogram(width=width_slider)
        changed, self.value = draw_min_brightness("brightness_gui", self.value, width_slider, width_box, value_max=self.value_max)
        self.dirty |= changed
        num_kept = int(self.kept.sum())
        imgui.text_colored(imgui.ImVec4(*COLOR_REMOVED / 255.0, 1.0), f"{len(self.kept) - num_kept} of {len(self.kept)} signals deleted")
        imgui.text_colored(imgui.ImVec4(*COLOR_KEPT / 255.0, 1.0), f"{num_kept} kept")
        if self.data.min_brightness_run:
            imgui.text_disabled(f"this run deleted signals under {self.data.min_brightness_run:g}")

        imgui.push_item_width(-hello_imgui.em_size(7.5))
        self.draw_display()
        imgui.pop_item_width()
        changed, self.show_kept = imgui.checkbox("kept masks", self.show_kept)
        self.dirty |= changed

        flag = f"--min-brightness {self.value:.4g}"
        hint = "An estimate: a run checks brightness before its final refit"
        copied, self.closed = self.draw_footer(text=flag, hint=hint, labels=("Copy", "Done"))
        if copied:
            imgui.set_clipboard_text(flag)

    def draw_on_image(self, corner: imgui.ImVec2, size: imgui.ImVec2, scale: float) -> None:
        """A tooltip listing the signals under the pointer."""
        if not imgui.is_item_hovered():
            return
        mouse = imgui.get_mouse_pos()
        found = self.signals_at(row=int((mouse.y - corner.y) / scale), col=int((mouse.x - corner.x) / scale))
        if len(found) > 0:
            imgui.set_tooltip("\n".join(f"signal {k}: brightness {self.data.brightness[k]:.2f}, {self.areas[k]:,} px" for k in found))
