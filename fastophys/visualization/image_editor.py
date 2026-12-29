"""
The frame the pixel mask editor and the min brightness picker share: a picture on the left that follows the settings
panel on the right, drawn into any imgui frame whose renderer is wgpu's ``ImguiRenderer``.
"""

import math

import numpy as np
import wgpu
from imgui_bundle import hello_imgui, imgui

COLOR_REMOVED = np.array([255.0, 40.0, 40.0], dtype=np.float32)
PERCENTILES_DISPLAY = (1.0, 99.8)
WIDTH_PANEL_EM = 21.0
SIZE_WINDOW = (1150, 780)
# texels on the texture's long side at least; wgpu's imgui backend samples linearly, so each pixel is repeated to keep
# its edges sharp when the image is drawn larger than the movie
TEXELS_LONG_SIDE = 1024
MAX_REPEAT = 8


def tint(image: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """
    A greyscale image with a color blended over it.

    Parameters
    ----------
    image : np.ndarray
        Shape (height, width).
    color : np.ndarray
        rgb from 0 to 255, shape (3,) or (height, width, 3).
    alpha : np.ndarray
        Shape (height, width). 0 shows the image alone, 1 the color alone.

    Returns
    -------
    np.ndarray
        uint8, shape (height, width, 3).
    """
    low, high = np.percentile(image, PERCENTILES_DISPLAY)
    grey = 255.0 * np.clip((image - low) / max(high - low, 1e-12), 0.0, 1.0)
    rgb = (1.0 - alpha[:, :, None]) * grey[:, :, None] + alpha[:, :, None] * color
    return np.ascontiguousarray(rgb.astype(np.uint8))


class ImageTexture:
    """An rgb image in a wgpu texture registered with an imgui backend, each pixel repeated to keep its edges sharp."""

    def __init__(self, backend, shape: tuple[int, int]):
        """
        Parameters
        ----------
        backend : wgpu.utils.imgui.ImguiWgpuBackend
            The backend of the ``ImguiRenderer`` that draws the image.
        shape : tuple[int, int]
            (height, width) of the images uploaded.
        """
        height, width = shape
        self.repeat = int(min(MAX_REPEAT, max(1, math.ceil(TEXELS_LONG_SIDE / max(height, width)))))
        self.device = wgpu.utils.get_default_device()
        self.backend = backend
        self.size = (width * self.repeat, height * self.repeat, 1)
        self.texture = self.device.create_texture(
            size=self.size,
            usage=wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.TEXTURE_BINDING,
            dimension=wgpu.TextureDimension.d2,
            format=wgpu.TextureFormat.rgba8unorm,
            mip_level_count=1,
            sample_count=1,
        )
        self.ref = backend.register_texture(self.texture.create_view())

    def upload(self, rgb: np.ndarray) -> None:
        """Write rgb, uint8 of shape (height, width, 3), to the texture."""
        rgb = np.repeat(np.repeat(rgb, self.repeat, axis=0), self.repeat, axis=1)
        rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)], axis=2)
        self.device.queue.write_texture(
            {"texture": self.texture, "mip_level": 0, "origin": (0, 0, 0)},
            np.ascontiguousarray(rgba),
            {"offset": 0, "bytes_per_row": self.size[0] * 4},
            self.size,
        )

    def release(self) -> None:
        """Unregister the texture from the backend."""
        self.backend.unregister_texture(self.ref)


class ImageEditor:
    """
    The state and the frame of an editor over an image. A subclass draws the picture (``compose``) and the panel
    (``draw_controls``), and may act on the pointer (``draw_on_image``); it sets ``dirty`` when the picture changes.
    """

    def __init__(self, images: dict[str, np.ndarray], labels: dict[str, str], opacity: float, backend=None):
        """
        Parameters
        ----------
        images : dict[str, np.ndarray]
            The images to choose from, each shape (height, width); the first is shown.
        labels : dict[str, str]
            The name of each image in the panel.
        opacity : float
            Mask opacity at the start.
        backend : wgpu.utils.imgui.ImguiWgpuBackend, optional
            The backend of the renderer drawing the editor; the image texture is made on it at the first frame.
        """
        self.images = images
        self.labels = labels
        self.opacity = opacity
        self.backend = backend
        self.shown = next(iter(images))
        self.texture = None
        self.hidden = False
        self.dirty = True
        self.closed = False

    def compose(self, opacity: float) -> np.ndarray:
        """The picture at a mask opacity, uint8 of shape (height, width, 3)."""
        raise NotImplementedError

    def draw_controls(self) -> None:
        """The settings panel."""
        raise NotImplementedError

    def draw_on_image(self, corner: imgui.ImVec2, size: imgui.ImVec2, scale: float) -> None:
        """Called after the picture is drawn at corner, with scale screen pixels per image pixel."""

    def update(self) -> None:
        """Redraw the picture after a change."""
        rgb = self.compose(opacity=0.0 if self.hidden else self.opacity)
        if self.texture is None:
            self.texture = ImageTexture(backend=self.backend, shape=rgb.shape[:2])
        self.texture.upload(rgb=rgb)
        self.dirty = False

    def release(self) -> None:
        """Unregister the image texture; the frame that drew it must be rendered first."""
        if self.texture is not None:
            self.texture.release()
            self.texture = None

    def draw_display(self) -> None:
        """The image shown and the mask opacity; Space hides the masks while held."""
        imgui.separator_text("Display")
        for name in self.images:
            if imgui.radio_button(self.labels[name], self.shown == name):
                self.shown, self.dirty = name, True
            imgui.same_line()
        imgui.new_line()
        changed, self.opacity = imgui.slider_float("mask opacity", self.opacity, 0.0, 1.0, "%.2f")
        self.dirty |= changed
        hidden = imgui.is_key_down(imgui.Key.space) and not imgui.get_io().want_text_input
        if hidden != self.hidden:
            self.hidden, self.dirty = hidden, True
        imgui.text_disabled("hold Space to hide the mask")

    def draw_footer(self, text: str, hint: str, labels: tuple[str, str]) -> tuple[bool, bool]:
        """A line of text with a tooltip and two buttons at the panel's bottom. Returns which button was clicked."""
        height_footer = 2 * imgui.get_frame_height_with_spacing() + imgui.get_text_line_height_with_spacing()
        imgui.set_cursor_pos_y(max(imgui.get_cursor_pos_y(), imgui.get_window_height() - height_footer))
        imgui.text_disabled(text)
        if imgui.is_item_hovered():
            imgui.set_tooltip(hint)
        width_button = (imgui.get_content_region_avail().x - imgui.get_style().item_spacing.x) / 2
        clicked_left = imgui.button(labels[0], imgui.ImVec2(width_button, 0))
        imgui.same_line()
        clicked_right = imgui.button(labels[1], imgui.ImVec2(width_button, 0))
        return clicked_left, clicked_right

    def draw_image(self) -> None:
        """The picture, fit to the room left of the panel."""
        avail = imgui.get_content_region_avail()
        height, width = self.images[self.shown].shape
        scale = max(min(avail.x / width, avail.y / height), 0.05)
        size = imgui.ImVec2(width * scale, height * scale)
        corner = imgui.get_cursor_screen_pos()
        imgui.image(self.texture.ref, size)
        self.draw_on_image(corner=corner, size=size, scale=scale)

    def gui(self) -> None:
        """One frame: the image on the left, the settings on the right."""
        if self.closed:
            return
        if self.dirty:
            self.update()
        width_panel = hello_imgui.em_size(WIDTH_PANEL_EM)
        imgui.begin_child("image", imgui.ImVec2(-width_panel - imgui.get_style().item_spacing.x, 0))
        self.draw_image()
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("controls", imgui.ImVec2(width_panel, 0))
        self.draw_controls()
        imgui.end_child()
