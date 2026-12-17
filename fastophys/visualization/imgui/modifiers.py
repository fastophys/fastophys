"""
Ctrl, shift, alt and super in the imgui windows, as the window system reports them on each click.

imgui learns the modifiers only from key_down and key_up events, and so does rendercanvas's glfw canvas. A release the
window never receives (a compositor shortcut such as Hyprland's super+shift binds, a key let go over another window)
leaves the key held until it is pressed again: every table click then acts as a shift-click, and keybinds without
shift stop firing. A click carries the modifiers held at that moment (Qt and the browser read them from the click;
glfw passes them to its mouse button callback, which rendercanvas ignores), so each click sets imgui's modifiers to
those before imgui sees it.
"""

import sys
from functools import partial

from imgui_bundle import imgui

IMGUI_KEYS = {
    "Control": imgui.Key.mod_ctrl,
    "Shift": imgui.Key.mod_shift,
    "Alt": imgui.Key.mod_alt,
    "Meta": imgui.Key.mod_super,
}
## glfw.MOD_* values, written out so that importing this module leaves glfw unloaded
GLFW_FLAGS = {"Control": 0x0002, "Shift": 0x0001, "Alt": 0x0004, "Meta": 0x0008}


def set_imgui_modifiers(io: imgui.IO, event: dict) -> None:
    """Sets imgui's modifier keys to the ones a pointer event holds."""
    for name, key in IMGUI_KEYS.items():
        io.add_key_event(key, name in event["modifiers"])


def on_glfw_mouse_button(canvas, callback, window, button: int, action: int, mods: int) -> None:
    """Sets a glfw canvas's modifiers to the ``mods`` glfw reports with the click, then runs the canvas's callback."""
    # NOTE: _key_modifiers is the private set rendercanvas 2.7 fills from key events and stamps on pointer events
    canvas._key_modifiers = tuple(sorted(name for name, flag in GLFW_FLAGS.items() if mods & flag))
    callback(window, button, action, mods)


def sync_modifiers(figure) -> None:
    """
    Sets the modifiers imgui reads in a fastplotlib figure to the window system's on every click in it.

    Its handler runs before imgui's own (order -99), so imgui takes the modifiers before the button.
    """
    glfw_canvas = sys.modules.get("rendercanvas.glfw")
    if glfw_canvas is not None and isinstance(figure.canvas, glfw_canvas.GlfwRenderCanvas):
        import glfw

        callback = glfw.set_mouse_button_callback(figure.canvas._window, None)
        glfw.set_mouse_button_callback(figure.canvas._window, partial(on_glfw_mouse_button, figure.canvas, callback))
    figure.canvas.add_event_handler(
        partial(set_imgui_modifiers, figure.imgui_renderer.backend.io), "pointer_down", "pointer_up", order=-100
    )
