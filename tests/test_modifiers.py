"""A click sets the modifiers imgui reads to the ones held at the click, so a shift released unseen stops acting held."""

import types
from functools import partial

from imgui_bundle import imgui  ## NOTE: before glfw, which then loads imgui_bundle's libglfw instead of its own

import glfw
import wgpu
from rendercanvas.glfw import GlfwRenderCanvas
from rendercanvas.offscreen import RenderCanvas
from wgpu.utils.imgui import ImguiRenderer

from fastophys.visualization.imgui.modifiers import GLFW_FLAGS, on_glfw_mouse_button, sync_modifiers


class ShiftLog:
    """Records imgui's shift on every frame."""

    def __init__(self):
        self.shift = []

    def __call__(self) -> None:
        imgui.begin("log")
        imgui.text("shift")
        imgui.end()
        self.shift.append(imgui.get_io().key_shift)


def submit(canvas: RenderCanvas, event_type: str, **fields) -> None:
    """Submits one event, dispatches it and draws two frames, as a canvas's loop does and an offscreen draw does not."""
    canvas.submit_event({"event_type": event_type, "time_stamp": 0.0, **fields})
    for _ in range(2):
        canvas._process_events()
        canvas.draw()


def click(canvas: RenderCanvas, modifiers: tuple) -> None:
    """Presses and releases the left button with ``modifiers`` held."""
    for event_type, buttons in (("pointer_down", (1,)), ("pointer_up", ())):
        submit(canvas, event_type, x=10, y=10, button=1, buttons=buttons, modifiers=modifiers, ntouches=0, touches={})


def test_a_click_sets_shift_to_the_clicks_after_a_release_imgui_never_saw():
    canvas = RenderCanvas(size=(400, 200), pixel_ratio=1)
    renderer = ImguiRenderer(wgpu.utils.get_default_device(), canvas)
    sync_modifiers(types.SimpleNamespace(canvas=canvas, imgui_renderer=renderer))
    log = ShiftLog()
    renderer.set_gui(log)
    canvas.request_draw(renderer.render)

    submit(canvas, "key_down", key="Shift", modifiers=("Shift",))
    assert log.shift[-1]
    click(canvas, modifiers=())
    assert not log.shift[-1]
    click(canvas, modifiers=("Shift",))
    assert log.shift[-1]


def test_a_glfw_click_carries_the_modifiers_glfw_reports_with_it():
    assert GLFW_FLAGS == {"Control": glfw.MOD_CONTROL, "Shift": glfw.MOD_SHIFT, "Alt": glfw.MOD_ALT, "Meta": glfw.MOD_SUPER}
    events = []
    canvas = types.SimpleNamespace(
        _pointer_lock=False,
        _pointer_inside=True,
        _pointer_buttons=(),
        _pointer_pos=(10, 10),
        _key_modifiers=("Shift",),
        submit_event=events.append,
        _follow_double_click=lambda action, button: None,
    )
    callback = partial(GlfwRenderCanvas._on_mouse_button, canvas)

    on_glfw_mouse_button(canvas, callback, None, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
    on_glfw_mouse_button(canvas, callback, None, glfw.MOUSE_BUTTON_LEFT, glfw.RELEASE, glfw.MOD_CONTROL | glfw.MOD_SHIFT)
    assert [event["modifiers"] for event in events] == [(), ("Control", "Shift")]
