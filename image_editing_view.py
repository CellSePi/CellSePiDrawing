import asyncio
import base64
import os
import typing
from collections import OrderedDict
from pathlib import Path
from collections import deque

import torch
from cellpose import dynamics
import cv2
import flet as ft
import numpy as np
import tifffile
import time
import lz4.frame
import gc
import copy

from drawing_tool import DrawingTool
from drawing_util import search_free_id, mask_shifting, rgb_to_hex, count_ids, _numba_process_2d_slice, _numba_build_canvas, _numba_get_cell_mean_3d, _numba_get_cell_mean_2d, _numba_delete_ids_inplace_3d, _numba_delete_ids_inplace_2d, _numba_bbox_for_ids_3d, _numba_bbox_for_ids_2d
from fast_image_util import rescale_image, normalize_image
from media_server import MediaServer


def get_outline_from_mask(mask_data):
    if mask_data.ndim == 3:
        outline = np.zeros_like(mask_data, dtype=np.uint16)
        for z in range(mask_data.shape[0]):
            outline[z] = _process_2d_slice(mask_data[z])
        return outline
    else:
        return _process_2d_slice(mask_data)


def _process_2d_slice(mask_slice):
    return _numba_process_2d_slice(mask_slice)

def _load_mask_data(path):
    data = np.load(path, allow_pickle=True).item()
    if data["masks"].dtype != np.uint16:
        data["masks"] = data["masks"].astype(np.uint16, copy=False)
    if data["outlines"].dtype != np.uint16:
        data["outlines"] = data["outlines"].astype(np.uint16, copy=False)
    return data

def load_image(image,mode,max_pixel,max_fraction,margin,lower_quantile,upper_quantile, auto_adjust=False, get_slice=-1, brightness=1.0, contrast=1.0,):
    shape = list(image.shape)
    check = image.ndim == 3

    if auto_adjust:
        image = image.astype(np.float32)
        image = normalize_image(image, margin, lower_quantile, upper_quantile)
        np.multiply(image, 255.0, out=image)
        np.clip(image, 0.0, 255.0, out=image)
        image = image.astype(np.uint8)
        if check:
            if not get_slice == -1:
                if 0 <= get_slice < image.shape[0]:
                    image = image[get_slice, :, :]
                else:
                    image = image[image.shape[0] - 1, :, :]
            else:
                image = np.max(image, axis=0)

    if not auto_adjust:
        if check:
            if not get_slice == -1:
                if 0 <= get_slice < image.shape[0]:
                    image = image[get_slice, :, :]
                else:
                    image = image[image.shape[0] - 1, :, :]
            else:
                image = np.max(image, axis=0)

        if brightness != 1.0 or contrast != 1.0:
            mean_lum = np.mean(image)

            mid_val = mean_lum * brightness

            alpha = brightness * contrast
            beta = mid_val * (1 - contrast)

            image = cv2.addWeighted(image, alpha, image, 0, beta)
            image = cv2.convertScaleAbs(image, alpha=1 / 256.0)
        else:
            image = cv2.convertScaleAbs(image, alpha=1 / 256.0)

    image = rescale_image(image, mode, max_pixel, max_fraction)

    return image, shape, check

def convert_npy_to_canvas(mask, outline,mode,max_pixel,max_fraction, mask_color, outline_color, opacity, slice_id=-1):
    """
    handles the conversion of the given file data

    Args:
        mask= the mask data stored in the numpy directory
        outline= the outline data stored in the numpy directory
    """
    if mask.ndim == 3:  # if 3d get the given slice or get a max projection
        mask_slice = mask[slice_id] if slice_id >= 0 else mask.any(axis=0)
        outline_slice = outline[slice_id] if slice_id >= 0 else outline.any(axis=0)
    else:  # 2d nothing to do
        mask_slice = mask
        outline_slice = outline

    mask_slice = mask_slice.astype(np.uint16, copy=False)
    outline_slice = outline_slice.astype(np.uint16, copy=False)
    mask_slice[outline_slice > 0] = 0

    mask_slice = rescale_image(mask_slice, mode, max_pixel, max_fraction, is_mask=True)
    if mode != "Disabled":
        outline_slice = get_outline_from_mask(mask_slice)

    image_mask = np.zeros((mask_slice.shape[0], mask_slice.shape[1], 4), dtype=np.uint8)

    _numba_build_canvas(
        mask_slice, outline_slice, image_mask,
        mask_color[2], mask_color[1], mask_color[0], opacity,
        outline_color[2], outline_color[1], outline_color[0]
    )

    encode_params = [cv2.IMWRITE_WEBP_QUALITY, 101]
    success, buffer = cv2.imencode('.webp', image_mask, encode_params)

    return base64.b64encode(buffer).decode('utf-8')

def convert_npy_to_confidence_canvas(
    overlay,
    slice_id=-1,
):
    """
    Konvertiert ein bereits erzeugtes RGBA-Confidence-Overlay
    in ein Base64-kodiertes WebP-Bild.
    """

    if overlay.ndim == 4:
        overlay_slice = (
            overlay[slice_id]
            if slice_id >= 0
            else np.max(overlay, axis=0)
        )
    elif overlay.ndim == 3 and overlay.shape[-1] == 4:
        overlay_slice = overlay
    else:
        raise ValueError(
            f"Unerwartete Overlay-Form: {overlay.shape}"
        )

    overlay_slice = np.ascontiguousarray(
        overlay_slice.astype(np.uint8, copy=False)
    )

    success, buffer = cv2.imencode(
        ".webp",
        overlay_slice,
        [cv2.IMWRITE_WEBP_QUALITY, 101],
    )

    if not success:
        raise ValueError("Confidence-Overlay konnte nicht kodiert werden.")

    return base64.b64encode(buffer).decode("utf-8")

def _get_cell_id_from_position(position, mask):
    """
    Get the cell ID from the clicked position.
    """
    x, y = int(position[0]), int(position[1])
    if mask.ndim == 3:
        if 0 <= y < mask.shape[1] and 0 <= x < mask.shape[2]:
            return mask[:, y, x]
        return None
    else:
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
            return mask[y, x]
        return None

class FluorescenceCache:
    def __init__(self, max_values=1000): #1.000 Values: ~380 KB (0,38 MB)
        self.fluorescence_cache = OrderedDict()
        self._max_values = max_values

    def clear(self):
        self.fluorescence_cache.clear()

    def get_fluorescence_value(self, cell_id, mask, np_image, image_dim, channel, zslice=None):
        if zslice == -1:
            zslice = None
        if image_dim not in self.fluorescence_cache:
            self.fluorescence_cache[image_dim] = OrderedDict()
        if channel not in self.fluorescence_cache[image_dim]:
            self.fluorescence_cache[image_dim][channel] = OrderedDict()
        if zslice not in self.fluorescence_cache[image_dim][channel]:
            self.fluorescence_cache[image_dim][channel][zslice] = OrderedDict()

        if cell_id in self.fluorescence_cache[image_dim][channel][zslice]:
            self.fluorescence_cache[image_dim][channel][zslice].move_to_end(cell_id)
            self.fluorescence_cache[image_dim][channel].move_to_end(zslice)
            self.fluorescence_cache[image_dim].move_to_end(channel)
            self.fluorescence_cache.move_to_end(image_dim)
            return self.fluorescence_cache[image_dim][channel][zslice][cell_id]

        if len(self.fluorescence_cache[image_dim][channel][zslice]) > self._max_values:
            self.fluorescence_cache[image_dim][channel][zslice].popitem(last=False)

        if mask.ndim == 3:
            val = float(_numba_get_cell_mean_3d(mask, np_image, cell_id))
        else:
            val = float(_numba_get_cell_mean_2d(mask, np_image, cell_id))

        self.fluorescence_cache[image_dim][channel][zslice][cell_id] = val
        self.fluorescence_cache[image_dim][channel][zslice].move_to_end(cell_id)

        return val


class ImageCache:
    _instance = None
    _initialized = False

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, max_images=3, error_manager = None):
        if self._initialized:
            if error_manager:
                self._error_manager = error_manager
            return
        self.cache = OrderedDict()
        self._max_images = max_images
        self._error_manager = error_manager
        self._initialized = True

    def get_image(self, path):
        if path in self.cache:
            self.cache.move_to_end(path)
            return self.cache[path]
        else:
            try:
                image = tifffile.memmap(path, mode='r')
            except Exception as e:
                if self._error_manager is not None:
                    self._error_manager.log_and_show(f"Could not read image file: {path}", e)
                return None
            self.add_image(path, image)
            return image

    def add_image(self, path, data):
        self.cache[path] = data
        self.cache.move_to_end(path)
        if len(self.cache) > self._max_images:
            self.cache.popitem(last=False)

    def clear(self):
        self.cache.clear()


class ImageEditingView(ft.Card):
    _instances = []
    _margin = 0.1
    _lower_quantile = 0.02
    _upper_quantile = 0.99
    _mode = "Disabled"
    _max_pixel = 1024
    _max_fraction = 0.25
    _main_color = ft.Colors.BLUE_ACCENT
    _flow_threshold= 0.4
    _eval_without_threshold=False
    _error_manager = None

    @classmethod
    def update_settings(cls, margin, low, up, mode,max_pixel,max_fraction, flow_threshold,eval_without_threshold, low_conf_thresh):
        cls._margin = margin
        cls._lower_quantile = low
        cls._upper_quantile = up
        cls._mode = mode
        cls._max_pixel = max_pixel
        cls._max_fraction = max_fraction
        cls._flow_threshold = flow_threshold
        cls._eval_without_threshold = eval_without_threshold
        cls._low_conf_threshold = low_conf_thresh

        for instance in cls._instances:
            instance.select_image(instance._image_id,instance._channel_id,instance._seg_channel_id,True)


    def __init__(self, on_mask_change: typing.Callable[[str, bool], None] = None, main_color:ft.Colors = None, error_manager=None):
        super().__init__()
        ImageEditingView._instances.append(self)
        if main_color is not None:
            ImageEditingView._main_color = main_color
        if error_manager is not None:
            ImageEditingView._error_manager = error_manager
        self.server = MediaServer()
        self._mask_paths = None
        self._main_paths = None
        self._mask_path = None  # Could set a mask_path for TESTING
        self._mask_data = None  # np.load(Path(self._mask_path), allow_pickle=True).item()
        self._confidence_mask_paths=None
        self._confidence_mask_path = None
        self._confidence_mask_data = None #np.load(Path(self._confidence_mask_path), allow_pickle=True).item()
        self._slice_id = -1
        self._image_3d = False
        self._image_id = None
        self._channel_id = None
        self._seg_channel_id = None
        self._save_lock = None
        self._action_lock = None
        self._image_cache = ImageCache(error_manager=self._error_manager)
        self._fluorescence_cache = FluorescenceCache()
        self._running_tasks = set()
        self.brightness = 1.0
        self.contrast = 1.0
        self.auto_adjust = False
        self.mask_color = (255, 0, 0)
        self.outline_color = (0, 255, 0)
        self.mask_opacity = 128
        self._user_2_5d = False
        self.on_mask_change = on_mask_change or (lambda y, x: None)
        self.mask_suffix = "_seg"
        self.expand = True
        self._max_history = 20
        self._redo_stack = deque(maxlen=self._max_history)
        self._undo_stack = deque(maxlen=self._max_history)
        self._edit_allowed = True
        self._mask_image = ft.Image(src="Placeholder", fit=ft.BoxFit.CONTAIN, visible=False, gapless_playback=True,
                                     left=0, right=0, top=0, bottom=0)
        self._confidence_mask_image = ft.Image(src="Placeholder", fit=ft.BoxFit.CONTAIN, visible=False, gapless_playback=True,
                                    left=0, right=0, top=0, bottom=0)
        self._main_image = ft.Image(src="Placeholder", fit=ft.BoxFit.CONTAIN, visible=False, gapless_playback=True,
                                     left=0, right=0, top=0, bottom=0)
        self.drawing_tool = DrawingTool(on_cell_drawn=self._cell_drawn, on_cell_deleted=self._delete_cell,
                                        on_show_ids=self._handle_show_ids)

        self._mask_button = ft.IconButton(icon=ft.Icons.REMOVE_RED_EYE, icon_color=ft.Colors.BLACK_12,
                                          style=ft.ButtonStyle(
                                              shape=ft.RoundedRectangleBorder(radius=12), ),
                                          on_click=self._show_mask,
                                          tooltip="Show Mask", hover_color=ft.Colors.WHITE_12, disabled=True)
        self._confidence_mask_button = ft.IconButton(icon=ft.Icons.HIGHLIGHT_ALT_ROUNDED, icon_color=ft.Colors.BLACK_12,
                                          style=ft.ButtonStyle(
                                              shape=ft.RoundedRectangleBorder(radius=12), ),
                                          on_click=self._show_confidence_mask,
                                          tooltip="Show Confidence Mask", hover_color=ft.Colors.WHITE_12, disabled=True)
        self._edit_button = ft.IconButton(icon=ft.Icons.BRUSH, icon_color=ft.Colors.BLACK_12,
                                          style=ft.ButtonStyle(
                                              shape=ft.RoundedRectangleBorder(radius=12), ), disabled=True,
                                          tooltip="Draw mode", hover_color=ft.Colors.WHITE_12,
                                          on_click=self._toggle_draw)
        self._delete_button = ft.IconButton(icon=ft.Icons.CLEAR, icon_color=ft.Colors.BLACK_12,
                                            style=ft.ButtonStyle(
                                                shape=ft.RoundedRectangleBorder(radius=12), ), disabled=True,
                                            tooltip="Delete mode", hover_color=ft.Colors.WHITE_12,
                                            on_click=self._toggle_delete)
        self._delete_mask_button = ft.IconButton(icon=ft.Icons.DELETE_FOREVER, icon_color=ft.Colors.WHITE_60,
                                                 style=ft.ButtonStyle(
                                                     shape=ft.RoundedRectangleBorder(radius=12), ),
                                                 tooltip="Delete the complete mask", hover_color=ft.Colors.WHITE_12,
                                                 on_click=lambda e: self.delete_mask())
        self._redo_button = ft.IconButton(icon=ft.Icons.REDO_SHARP, icon_color=ft.Colors.BLACK_12,
                                          style=ft.ButtonStyle(
                                              shape=ft.RoundedRectangleBorder(radius=12), ),
                                          tooltip="Redo action", hover_color=ft.Colors.WHITE_12,
                                          on_click=self.redo_stack, disabled=True)

        self._undo_button = ft.IconButton(icon=ft.Icons.UNDO_SHARP, icon_color=ft.Colors.BLACK_12,
                                          style=ft.ButtonStyle(
                                              shape=ft.RoundedRectangleBorder(radius=12), ),
                                          tooltip="Undo action", hover_color=ft.Colors.WHITE_12,
                                          on_click=self.undo_stack, disabled=True)

        # controls for visible cell id and value, when hovered over the cell mask
        self._show_id_checkbox = ft.IconButton(
            icon=ft.CupertinoIcons.NUMBER_CIRCLE_FILL,
            icon_color=ft.Colors.BLACK_12,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=12), ),
            hover_color=ft.Colors.WHITE_12,
            selected=False,
            disabled=True,
            on_click=self._toggle_cell_info,
            tooltip="By hovering over the image: Show ids and values of the cells."
        )
        self._id_info = ft.Container(
            content=ft.DataTable(
                columns=[
                    ft.DataColumn(label=ft.Text("ID", color=ft.Colors.WHITE)),
                    ft.DataColumn(label=ft.Text("Value", color=ft.Colors.WHITE)),
                ],
                rows=[
                ],
                border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                border_radius=10,
                bgcolor=ft.Colors.BLACK_26,
                width=180,
                column_spacing=8,

            ),
            border_radius=10,
            visible=False,
            right=5,
            top=5,
            ignore_interactions=True,
        )


        self._slider_2_5d = ft.Slider(
            min=0, max=100, divisions=None, label="Slice: {value}", value=0,
            opacity=1.0 if self._user_2_5d else 0.0, height=20, width=170,
            active_color=ft.Colors.WHITE_60, thumb_color=ft.Colors.WHITE, disabled=True,
            animate_opacity=ft.Animation(duration=600, curve=ft.AnimationCurve.LINEAR_TO_EASE_OUT),
            on_change=self._slider2_5d_change
        )
        self._slider_2d = ft.CupertinoSlidingSegmentedButton(
            selected_index=0 if not self._user_2_5d else 1,
            thumb_color=ft.Colors.WHITE,
            bgcolor=ft.Colors.WHITE_60,
            padding=ft.Padding.symmetric(vertical=0, horizontal=0),
            controls=[
                ft.Text("2D", color=ft.Colors.BLACK, weight=ft.FontWeight.BOLD),
                ft.Text("2.5D", color=ft.Colors.BLACK, weight=ft.FontWeight.BOLD)
            ],
            on_change=self._slider2d_update
        )
        self._shifting_check_box = ft.IconButton(
            icon=ft.Icon(ft.Icons.FORMAT_LIST_NUMBERED, color=ft.Colors.WHITE_60),
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=12), ),
            hover_color=ft.Colors.WHITE_12,
            selected_icon=ft.Icon(ft.Icons.FORMAT_LIST_NUMBERED, color=ft.Colors.WHITE),
            selected=False,
            on_click=self._toggle_shifting,
            tooltip="Shifts the IDs when a mask gets changed to restore a continuous order without gaps."
        )
        self.mask_number = ft.Text("0",tooltip="Number of masks",weight=ft.FontWeight.BOLD,color=ft.Colors.WHITE,size=15)
        self.control_tools = ft.Container(ft.Container(ft.Row(
            [self._undo_button,
             self._redo_button,
             self._shifting_check_box,
             self._edit_button,
             self._delete_button,
             self._mask_button,
             self._confidence_mask_button,
             self._slider_2d,
             ft.Container(
                 content=self._slider_2_5d,
                 theme=ft.Theme(
                     slider_theme=ft.SliderTheme(
                         value_indicator_text_style=ft.TextStyle(color=ft.Colors.BLACK, size=15,
                                                                 weight=ft.FontWeight.BOLD),
                     )
                 ),
                 dark_theme=ft.Theme(
                     slider_theme=ft.SliderTheme(
                         value_indicator_text_style=ft.TextStyle(color=ft.Colors.BLACK, size=15,
                                                                 weight=ft.FontWeight.BOLD),
                     )
                 ),
             ),
             self._delete_mask_button,
             self._show_id_checkbox,
             self.mask_number,
             ], spacing=2, alignment=ft.MainAxisAlignment.CENTER, height=38,
        ), bgcolor=self._main_color, expand=True, border_radius=ft.BorderRadius.vertical(top=0, bottom=12),

        ))
        self.image_stack = ft.InteractiveViewer(content=ft.Stack([self._main_image,
                                                                  self._mask_image,
                                                                  self._confidence_mask_image,
                                                                  self.drawing_tool,
                                                                  ]), expand=True,
                                                max_scale=10)

        self.content = ft.Stack([
            ft.Column(controls=[ft.Container(self.image_stack, alignment=ft.Alignment.CENTER, expand=True, padding=ft.Padding.only(top=5,bottom=5),),
                                self.control_tools], spacing=0),
            self._id_info,
        ])

    def set_mask_paths(self, mask_paths: list):
        self._mask_paths = mask_paths

    def set_main_paths(self, main_paths: list):
        self._main_paths = main_paths

    def set_confidence_mask_paths(self, confidence_mask_paths: list):
        self._confidence_mask_paths = confidence_mask_paths

    def set_confidence_mask_paths(self, confidence_mask_paths: list):
        self._confidence_mask_paths = confidence_mask_paths

    def set_colors(self, mask_color, outline_color, opacity):
        if mask_color is not None:
            self.mask_color = mask_color
        if outline_color is not None:
            self.drawing_tool.draw_color = rgb_to_hex(outline_color)
            self.outline_color = outline_color
        if opacity is not None:
            self.mask_opacity = opacity
        self.page.run_task(self.update_mask_image)

    def reset_image(self, without_update=False):
        self._main_image.src = "Placeholder"
        self._main_image.visible = False
        self._seg_channel_id = None
        self._image_id = None
        self._mask_path = None
        self._mask_data = None
        self._mask_image.src = "Placeholder"
        self._mask_image.visible = False
        self._confidence_mask_image.src = "Placeholder"
        self._confidence_mask_image.visible = False
        self._mask_button.tooltip = "Show mask"
        self._confidence_mask_button.tooltip = "Show Confidence Mask"
        self._mask_button.icon_color = ft.Colors.BLACK_12
        self._confidence_mask_button.icon_color = ft.Colors.BLACK_12
        self._mask_button.disabled = True
        self._confidence_mask_button.disabled = True
        self._edit_button.icon_color = ft.Colors.BLACK_12
        self._edit_button.disabled = True
        self._delete_button.icon_color = ft.Colors.BLACK_12
        self._delete_button.disabled = True
        self.drawing_tool.deactivate_drawing()
        self.drawing_tool.deactivate_delete()
        self._redo_stack.clear()
        self._undo_stack.clear()
        self._redo_button.disabled = True
        self._undo_button.disabled = True
        self._redo_button.icon_color = ft.Colors.BLACK_12
        self._redo_button.disabled = True
        self._undo_button.icon_color = ft.Colors.BLACK_12
        self._undo_button.disabled = True
        self._image_cache.clear()
        self._show_id_checkbox.disabled = True
        self._show_id_checkbox.icon_color = ft.Colors.BLACK_12
        self._show_id_checkbox.selected = False
        self.drawing_tool.deactivate_cell_info()
        self._id_info.visible = False
        self._fluorescence_cache.clear()
        self.cancel_all_tasks()
        self._edit_allowed = True
        self._delete_mask_button.icon_color = ft.Colors.WHITE_60
        self._delete_mask_button.disabled = False
        self.server._rendered_cache.clear()
        self.mask_number.value = "0"
        if not without_update:
            self._main_image.update()
            self._mask_image.update()
            self._confidence_mask_image.update()
            self._mask_button.update()
            self._confidence_mask_button.update()
            self._edit_button.update()
            self._delete_button.update()
            self._redo_button.update()
            self._undo_button.update()
            self._show_id_checkbox.update()
            self._id_info.update()
            self._delete_mask_button.update()
            self.mask_number.update()
        gc.collect()

    def select_image(self, img_id, channel_id, seg_channel_id,reload=False):

        if img_id is None or channel_id is None or seg_channel_id is None:
            return
        self.page.run_task(self.select_image_async, img_id, channel_id, seg_channel_id,reload)

    async def select_image_async(self, img_id, channel_id, seg_channel_id,reload=False):
        self._slice_id = -1 if not self._user_2_5d else self._slice_id
        if self._seg_channel_id != seg_channel_id or self._image_id != img_id or reload:
            await self._load_mask_image(img_id, seg_channel_id)
            if self._confidence_mask_button.icon_color == ft.Colors.WHITE:
                await self._load_confidence_mask_image(img_id, seg_channel_id)
            else:
                self._confidence_mask_image.visible = False
                self._confidence_mask_image.src = "Placeholder"
                self._confidence_mask_image.update()
            #TODO hier maybe wenn vorhanden die confidence mask laden
            # reset undo/redo when a new image is selected
            if not self._mask_button.disabled:
                self._show_id_checkbox.disabled = False
                self._confidence_mask_button.disabled = False
                self._confidence_mask_button.icon_color= ft.Colors.WHITE if self._confidence_mask_button.icon_color == ft.Colors.WHITE else ft.Colors.WHITE_60 #TODO: Check right white tone
                self._confidence_mask_button.update()
                if self._show_id_checkbox.selected:
                    self._show_id_checkbox.icon_color = ft.Colors.WHITE
                else:
                    self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
                self._show_id_checkbox.update()
            else:
                self._show_id_checkbox.disabled = True
                self._show_id_checkbox.selected = False
                self.drawing_tool.deactivate_cell_info()
                self._show_id_checkbox.icon_color = ft.Colors.BLACK_12
                self._show_id_checkbox.update()
                self._id_info.visible = False
                self._id_info.update()
            self._redo_stack.clear()
            self._undo_stack.clear()
            self._redo_button.disabled = True
            self._undo_button.disabled = True
            self._redo_button.icon_color = ft.Colors.BLACK_12
            self._redo_button.disabled = True
            self._undo_button.icon_color = ft.Colors.BLACK_12
            self._undo_button.disabled = True
            self._redo_button.update()
            self._undo_button.update()

        self._image_id = img_id
        self._channel_id = channel_id
        self._seg_channel_id = seg_channel_id
        await self._load_main_image(img_id, channel_id)
        gc.collect()

    async def _load_main_image(self, img_id, channel_id):
        if self._main_paths is not None:
            if img_id in self._main_paths:
                if channel_id in self._main_paths[img_id]:
                    await self._load_main_image_with_path(self._main_paths[img_id][channel_id])
                    return
        self._image_3d = False
        self._main_image.src = "Placeholder"
        self._mask_image.visible = False
        self._confidence_mask_image.visible =False
        self._main_image.update()

    async def _slider2d_update(self, e):
        if int(e.data) == 1:
            self._slider_2_5d.opacity = 1.0
            self._user_2_5d = True
        else:
            self._slider_2_5d.opacity = 0.0
            self._user_2_5d = False

        await self._slider2_5d_change()
        self._slider_2_5d.update()

    async def _slider2_5d_change(self, e=None):
        if self._user_2_5d:
            self._slice_id = int(self._slider_2_5d.value)
        else:
            self._slice_id = -1

        if self._main_image.src != "Placeholder":
            await self._load_main_image(self._image_id, self._channel_id)
            self.page.run_task(self.update_mask_image)
            if self._image_3d:
                self._redo_stack.clear()
                self._undo_stack.clear()
                self._redo_button.disabled = True
                self._undo_button.disabled = True
                self._redo_button.icon_color = ft.Colors.BLACK_12
                self._undo_button.icon_color = ft.Colors.BLACK_12
                self._redo_button.update()
                self._undo_button.update()

    def cancel_all_tasks(self):
        for task in self._running_tasks:
            task.cancel()
        self._running_tasks.clear()

    async def _update_main_image(self, path):
        """
        Updates the main image with the new brightness and contrast values.
        """
        if self.auto_adjust:
            keys = (path, self._slice_id,self._mode,self._max_pixel,self._max_fraction, True, self._margin, self._lower_quantile, self._upper_quantile)
        else:
            keys = (path, self._slice_id,self._mode,self._max_pixel,self._max_fraction, False, self.brightness, self.contrast)

        entry = self.server.get_cached_entry(keys)

        if entry:
            shape = entry["shape"]
            img_3d = entry["is_3d"]
            self.server.update_image(self.server._image, keys, shape, img_3d)
        else:
            image_data = await asyncio.to_thread(self._image_cache.get_image, path)
            data, shape, img_3d = await asyncio.to_thread(
                load_image, image_data,self._mode,self._max_pixel,self._max_fraction,self._margin, self._lower_quantile, self._upper_quantile, self.auto_adjust, self._slice_id, self.brightness, self.contrast
            )
            self.server.update_image(data, keys, shape, img_3d)

        self._main_image.src = f"{self.server.base_url}/image?t={time.time()}"
        self._main_image.visible = True
        self._main_image.update()

        return shape, img_3d

    async def update_main_image_with_brightness_contrast(self, path):
        task = asyncio.create_task(self._update_main_image(path))
        self._running_tasks.add(task)
        try:
            await task
        except asyncio.CancelledError:
            return
        finally:
            self._running_tasks.discard(task)

    async def _load_main_image_with_path(self, path):
        self.cancel_all_tasks()
        shape, img_3d = await self._update_main_image(path)

        if img_3d:
            self.drawing_tool.set_bounds(shape[2], shape[1])
            self._image_3d = True
            if self._slider_2_5d.opacity == 1.0 and self.check_edit_allowed():
                if self._edit_button.disabled:
                    self._edit_button.icon_color = ft.Colors.WHITE_60
                    self._edit_button.disabled = False
                    self._edit_button.update()
                if self._delete_button.disabled:
                    self._delete_button.icon_color = ft.Colors.WHITE_60
                    self._delete_button.disabled = False
                    self._delete_button.update()
                if not self._mask_button.disabled:
                    self._show_id_checkbox.disabled = False
                    self._confidence_mask_button.disabled = False
                    self._confidence_mask_button.icon_color = ft.Colors.WHITE_60
                    self._confidence_mask_button.update()
                    if self._show_id_checkbox.selected:
                        self._show_id_checkbox.icon_color = ft.Colors.WHITE
                    else:
                        self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
                    self._show_id_checkbox.update()
                else:
                    self._show_id_checkbox.disabled = True
                    self._show_id_checkbox.selected = False
                    self.drawing_tool.deactivate_cell_info()
                    self._show_id_checkbox.icon_color = ft.Colors.BLACK_12
                    self._show_id_checkbox.update()
                    self._id_info.visible = False
                    self._id_info.update()

            else:
                if self.check_edit_allowed():
                    if self._edit_button.disabled:
                        self._edit_button.icon_color = ft.Colors.WHITE_60
                        self._edit_button.disabled = False
                        self._edit_button.update()
                    if self._delete_button.disabled:
                        self._delete_button.icon_color = ft.Colors.WHITE_60
                        self._delete_button.disabled = False
                        self._delete_button.update()
                else:
                    self._edit_button.icon_color = ft.Colors.BLACK_12
                    self._edit_button.disabled = True
                    self._edit_button.update()
                    self.drawing_tool.deactivate_drawing()
                    self._delete_button.icon_color = ft.Colors.BLACK_12
                    self._delete_button.disabled = True
                    self._delete_button.update()
                    self.drawing_tool.deactivate_delete()
                if self._slider_2_5d.opacity != 1.0:
                    if not self._mask_button.disabled:
                        self._show_id_checkbox.disabled = False
                        self._confidence_mask_button.disabled = False
                        self._confidence_mask_button.icon_color = ft.Colors.WHITE_60
                        self._confidence_mask_button.update()
                        if self._show_id_checkbox.selected:
                            self._show_id_checkbox.icon_color = ft.Colors.WHITE
                        else:
                            self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
                        self._show_id_checkbox.update()
                    self._id_info.visible = False
                    self._id_info.update()
                    self._show_id_checkbox.update()
            self._slider_2_5d.max = shape[0] - 1
            self._slider_2_5d.value = self._slider_2_5d.value if self._slider_2_5d.value<=(shape[0] -1) else shape[0] -1
            self._slider_2_5d.divisions = shape[0] - 1
            self._slider_2_5d.disabled = False
            self._slider_2_5d.update()
        else:
            self.drawing_tool.set_bounds(shape[1], shape[0])
            self._image_3d = False
            if self.check_edit_allowed():
                if self._edit_button.disabled:
                    self._edit_button.icon_color = ft.Colors.WHITE_60
                    self._edit_button.disabled = False
                    self._edit_button.update()
                if self._delete_button.disabled:
                    self._delete_button.icon_color = ft.Colors.WHITE_60
                    self._delete_button.disabled = False
                    self._delete_button.update()
            else:
                self._edit_button.icon_color = ft.Colors.BLACK_12
                self._edit_button.disabled = True
                self._edit_button.update()
                self.drawing_tool.deactivate_drawing()
                self._delete_button.icon_color = ft.Colors.BLACK_12
                self._delete_button.disabled = True
                self._delete_button.update()
                self.drawing_tool.deactivate_delete()
            self._slider_2_5d.value = 0
            self._slice_id = 0
            self._slider_2_5d.max = 1
            self._slider_2_5d.divisions = None
            self._slider_2_5d.disabled = True
            self._slider_2_5d.update()

    async def _load_mask_image(self, img_id, seg_channel_id):
        if self._mask_paths is not None:
            if img_id in self._mask_paths:
                if seg_channel_id in self._mask_paths[img_id]:
                    new_path = self._mask_paths[img_id][seg_channel_id]
                    if new_path != self._mask_path:
                        self._mask_data = await asyncio.to_thread(_load_mask_data,
                                                                  Path(self._mask_paths[img_id][seg_channel_id]))
                        self._mask_path = new_path

                    data = await asyncio.to_thread(convert_npy_to_canvas, self._mask_data["masks"],
                                                   self._mask_data["outlines"],self._mode,self._max_pixel,self._max_fraction,
                                                   self.mask_color, self.outline_color,
                                                   self.mask_opacity,
                                                   slice_id=self._slice_id)
                    self._mask_image.src = data
                    self._mask_image.update()
                    if not self._mask_image.visible:
                        self._mask_button.icon_color = ft.Colors.WHITE_60
                        self._mask_button.tooltip = "Show mask"
                        self._mask_button.disabled = False
                        self._mask_button.update()
                    self.page.run_task(self.update_mask_number)
                    return

        self._mask_path = None
        self._mask_data = None
        self._mask_image.src = "Placeholder"
        self._mask_image.visible = False
        self._mask_image.update()
        self._mask_button.tooltip = "Show mask"
        self._mask_button.icon_color = ft.Colors.BLACK_12
        self._mask_button.disabled = True
        self._mask_button.update()
        self.mask_number.value = "0"
        self.mask_number.update()

    async def _load_confidence_mask_image(self, img_id, seg_channel_id):
        # 1. Prüfen, ob eine normale Segmentierungsmaske verfügbar ist
        if (self._mask_button.disabled or self._mask_data is None) and not self._confidence_mask_button.icon_color == ft.Colors.WHITE :
            self._confidence_mask_image.visible = False
            self._confidence_mask_image.src = "Placeholder"
            self._confidence_mask_image.update()
            return

        # 2. Prüfen, ob die Confidence-Maske bereits geladen ist
        if (self._confidence_mask_data is not None
                and self._confidence_mask_path is not None
                and self._confidence_mask_path == self._get_confidence_mask_path(img_id, seg_channel_id)
        ):
            pass  # Daten können direkt wiederverwendet werden

        else:
            confidence_path = self._get_confidence_mask_path(
                img_id, seg_channel_id
            )

            # 3. Existiert die gespeicherte Confidence-Maske?
            if confidence_path is not None and confidence_path.exists():
                self._confidence_mask_data = await asyncio.to_thread(
                    _load_mask_data, confidence_path
                )
                self._confidence_mask_path = confidence_path

            else:
                # 4. Confidence-Maske neu generieren
                if "flows" not in self._mask_data:
                    self.page.show_dialog(ft.SnackBar(ft.Text("There are no flow values. Retrain model.")))
                    self.page.update()
                    return
                self._confidence_mask_data = await asyncio.to_thread(
                    self._generate_confidence_mask_3D,
                    self._mask_data,
                )


                # 5. Neu erzeugte Maske speichern
                # Hier deine Speicherfunktion aufrufen und den Pfad registrieren
                self._confidence_mask_path = await asyncio.to_thread(
                    self._save_confidence_mask,
                    img_id,
                    seg_channel_id,
                    self._confidence_mask_data,
                )

                # Pfad im Dictionary aktualisieren
                if self._confidence_mask_paths is None:
                    self._confidence_mask_paths = {}

                self._confidence_mask_paths.setdefault(img_id, {})[
                    seg_channel_id
                ] = self._confidence_mask_path

        # 6. Overlay für den aktuellen Slice erzeugen
        data = await asyncio.to_thread(
                    convert_npy_to_confidence_canvas,
                    self._confidence_mask_data["overlay"],
                    self._slice_id,
                )

        self._confidence_mask_image.src = data
        self._confidence_mask_image.visible = True
        self._confidence_mask_image.update()

    async def update_mask_number(self):
        if self._mask_data is None:
            return
        total_masks = count_ids(self._mask_data["masks"], self._slice_id)
        self.mask_number.value = str(total_masks)
        self.mask_number.update()

    async def update_mask_image(self, reset=False):
        if reset:
            self._mask_path = None
        if self._mask_path is not None:
            await self._async_update_mask_image()
        elif self._mask_paths is not None and self._image_id in self._mask_paths and self._seg_channel_id in \
                self._mask_paths[self._image_id] and self._mask_paths[self._image_id][self._seg_channel_id] is not None:
            self._mask_path = self._mask_paths[self._image_id][self._seg_channel_id]
            self._mask_data = await asyncio.to_thread(_load_mask_data,
                                                      Path(self._mask_path))
            await self._async_update_mask_image()
        else:
            self._mask_image.src = "Placeholder"
            self._mask_image.visible = False
            self._mask_image.update()
            self._mask_button.tooltip = "Show mask"
            self._mask_button.icon_color = ft.Colors.BLACK_12
            self._mask_button.disabled = True
            self._mask_button.update()
            self.mask_number.value = "0"
            self.mask_number.update()


        if not self._mask_button.disabled:
            self._show_id_checkbox.disabled = False
            if self._show_id_checkbox.selected:
                self._show_id_checkbox.icon_color = ft.Colors.WHITE
            else:
                self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
            self._show_id_checkbox.update()
        else:
            self._show_id_checkbox.disabled = True
            self._show_id_checkbox.selected = False
            self.drawing_tool.deactivate_cell_info()
            self._show_id_checkbox.icon_color = ft.Colors.BLACK_12
            self._show_id_checkbox.update()
            self._id_info.visible = False
            self._id_info.update()


    async def _async_update_mask_image(self):
        if self._mask_data is None:
            return
        mask = self._mask_data["masks"]
        outline = self._mask_data["outlines"]
        data = await asyncio.to_thread(convert_npy_to_canvas, mask, outline,self._mode,self._max_pixel,self._max_fraction, self.mask_color,
                                       self.outline_color, self.mask_opacity, self._slice_id)
        self._mask_image.src = data
        self._mask_image.update()
        if not self._mask_image.visible:
            self._mask_button.icon_color = ft.Colors.WHITE_60
            self._mask_button.tooltip = "Show mask"
            self._mask_button.disabled = False
            self._mask_button.update()

        self.page.run_task(self.update_mask_number)

    async def _show_mask(self, e):
        self._mask_image.visible = not self._mask_image.visible
        self._mask_image.update()
        self._mask_button.icon_color = ft.Colors.WHITE if self._mask_image.visible else ft.Colors.WHITE_60
        self._mask_button.tooltip = "Hide mask" if self._mask_image.visible else "Show mask"
        self._mask_button.update()

    async def _show_confidence_mask(self):
        self._confidence_mask_image.visible = not self._confidence_mask_image.visible
        self._confidence_mask_image.update()
        self._confidence_mask_button.icon_color = ft.Colors.WHITE if self._confidence_mask_image.visible else ft.Colors.WHITE_60
        self._confidence_mask_button.tooltip = "Hide Confidence Mask" if self._confidence_mask_image.visible else "Show Confidence Mask"
        self._confidence_mask_button.update()

        if self._confidence_mask_image.visible:
            await self._load_confidence_mask_image(
                self._image_id,
                self._seg_channel_id,
            )


    async def _toggle_draw(self, e):
        self._edit_button.icon_color = ft.Colors.WHITE if self._edit_button.icon_color == ft.Colors.WHITE_60 else ft.Colors.WHITE_60
        self._edit_button.update()
        if self._edit_button.icon_color == ft.Colors.WHITE:
            self._delete_button.icon_color = ft.Colors.WHITE_60
            self._delete_button.update()
            self.drawing_tool.draw()
        else:
            self.drawing_tool.deactivate_drawing()

    async def _toggle_delete(self, e):
        self._delete_button.icon_color = ft.Colors.WHITE if self._delete_button.icon_color == ft.Colors.WHITE_60 else ft.Colors.WHITE_60
        self._delete_button.update()
        if self._delete_button.icon_color == ft.Colors.WHITE:
            if not self._edit_button.disabled:
                self._edit_button.icon_color = ft.Colors.WHITE_60
                self._edit_button.update()
                self.drawing_tool.delete()
        else:
            self.drawing_tool.deactivate_delete()

    async def _toggle_shifting(self, e):
        e.control.selected = not e.control.selected
        e.control.update()

    async def _toggle_cell_info(self, e):
        self._show_id_checkbox.selected = not self._show_id_checkbox.selected
        if not self._mask_button.disabled and self._show_id_checkbox.selected:
            self.drawing_tool.show_cell_info()
            self._show_id_checkbox.icon_color = ft.Colors.WHITE
        else:
            self.drawing_tool.deactivate_cell_info()
            self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
        self._show_id_checkbox.update()

    def _cell_drawn(self, lines_data: list[tuple[tuple[float, float], tuple[float, float]]]):
        if not lines_data or len(lines_data) == 0:
            return
        data_to_pass = lines_data.copy()
        self.page.run_task(self._task_draw_cell, data_to_pass)

    async def _task_draw_cell(self, data):
        lock = await self._get_action_lock()
        async with lock:
            await self._async_draw_cell_3D(data)

    async def _async_draw_cell_3D(self, lines_data: list):
        # update the mask data
        # gets the pixels that build the lines of the drawn cell
        is_new_mask = False
        if self._mask_path is None:  # currently no mask is given
            if self._image_id is None or self._seg_channel_id is None or not self._image_id in self._main_paths or not self._seg_channel_id in \
                                                                                                                       self._main_paths[
                                                                                                                           self._image_id]:
                return
            is_new_mask = True
            image_path = self._main_paths[self._image_id][self._seg_channel_id]
            directory, filename = os.path.split(image_path)
            name, _ = os.path.splitext(filename)
            mask_file_name = f"{name}{self.mask_suffix}.npy"
            self._mask_path = os.path.join(directory, mask_file_name)
            if self._image_id not in self._mask_paths:
                self._mask_paths[self._image_id] = {}
            self._mask_paths[self._image_id][self._seg_channel_id] = self._mask_path
            image_width, image_height = self.drawing_tool.get_bounds()
            if not self._image_3d:
                # 2D Case
                self._mask_data = {
                    "masks": np.zeros((image_height, image_width), dtype=np.uint16),
                    "outlines": np.zeros((image_height, image_width), dtype=np.uint16)
                }
            else:
                # 3D-Image Case (with Z-Slices)
                self._mask_data = {
                    "masks": np.zeros((int(self._slider_2_5d.max + 1), image_height, image_width), dtype=np.uint16),
                    "outlines": np.zeros((int(self._slider_2_5d.max + 1), image_height, image_width), dtype=np.uint16)
                }

        mask = self._mask_data["masks"]
        outline = self._mask_data["outlines"]


        mask_3d = mask if mask.ndim == 3 else None
        outline_3d = outline if outline.ndim == 3 else None

        draw_on_all_slices = (
                self._image_3d and
                self._slice_id == -1
        )

        if mask.ndim == 3 and not draw_on_all_slices:
            if self._slice_id < 0:
                raise ValueError("slice_id should be non-negative")
            mask = mask[self._slice_id]

        if outline.ndim == 3 and not draw_on_all_slices:
            if self._slice_id < 0:
                raise ValueError("slice_id should be non-negative")
            outline = outline[self._slice_id]

        free_id = await asyncio.to_thread(search_free_id, mask, outline,
                                          self._slice_id)  # search for the next free id in mask and outline

        pts = np.array([[l[0][0], l[0][1]] for l in lines_data], dtype=np.int32)

        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)

        mask_height, mask_width = mask.shape[-2], mask.shape[-1]
        padding = 3
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(mask_height, y_max + padding)
        x_max = min(mask_width, x_max + padding)

        patch_height = y_max - y_min
        patch_width = x_max - x_min

        temp_mask_patch = np.zeros((patch_height, patch_width), dtype=np.uint8)
        local_pts = pts - [x_min, y_min]
        cv2.fillPoly(temp_mask_patch, [local_pts], 1)

        if not np.any(temp_mask_patch):
            return

        if not self._image_3d:
            old_patch = self._mask_data["masks"][y_min:y_max, x_min:x_max]
            contiguos_patch = np.ascontiguousarray(old_patch)
            compressed_patch = lz4.frame.compress(contiguos_patch)

            patch_shape = contiguos_patch.shape
            inverse_action = ("restore_state", (False, y_min, x_min, compressed_patch, patch_shape))
        else:
            if draw_on_all_slices:
                z_min = 0
                z_max = self._mask_data["masks"].shape[0]
            else:
                z_min = self._slice_id
                z_max = self._slice_id + 1
            old_patch = self._mask_data["masks"][z_min:z_max, y_min:y_max, x_min:x_max]
            contiguos_patch = np.ascontiguousarray(old_patch)
            compressed_patch = lz4.frame.compress(contiguos_patch)

            patch_shape = contiguos_patch.shape
            inverse_action = ("restore_state", (True, z_min, y_min, x_min, compressed_patch, patch_shape))

        kernel = np.ones((3, 3), dtype=np.uint8)

        if draw_on_all_slices:
            inner_pixels = cv2.erode(temp_mask_patch, kernel, borderValue=0)

            outline_mask_patch = (
                    (temp_mask_patch == 1) &
                    (inner_pixels == 0)
            )

            fill_mask_patch = (
                    (temp_mask_patch == 1) &
                    (~outline_mask_patch)
            )
            for z in range(mask_3d.shape[0]):
                current_mask = mask_3d[z]
                current_outline = outline_3d[z]

                c_mask_patch = current_mask[y_min:y_max, x_min:x_max]
                c_out_patch = current_outline[y_min:y_max, x_min:x_max]

                affected_ids = np.unique(
                    c_mask_patch[temp_mask_patch == 1]
                )

                affected_outline_ids = np.unique(
                    c_out_patch[temp_mask_patch == 1]
                )

                affected_ids = np.unique(
                    np.concatenate([affected_ids, affected_outline_ids])
                )

                affected_ids = affected_ids[affected_ids != 0]
                affected_ids = affected_ids[affected_ids != free_id]

                # refill the border if deleted in 3D mode
                affected_cells = {}

                for cid in affected_ids:
                    affected_cells[cid] = (
                            (current_mask == cid) |
                            (current_outline == cid)
                    ).copy()

                c_mask_patch[fill_mask_patch] = free_id
                c_out_patch[outline_mask_patch] = free_id

                for cid, cell in affected_cells.items():

                    cell = cell.astype(np.uint8)

                    # remove overlap with new cell
                    cell_patch = cell[y_min:y_max, x_min:x_max]
                    cell_patch[temp_mask_patch == 1] = 0

                    c_mask_patch[c_mask_patch == cid] = 0
                    c_out_patch[c_out_patch == cid] = 0

                    if np.sum(cell_patch) == 0:
                        continue

                    inner = cv2.erode(
                        cell,
                        kernel,
                        borderValue = 0
                    )

                    cell_part = cell[y_min:y_max, x_min:x_max]
                    inner_part = inner[y_min:y_max, x_min:x_max]

                    new_outline = (
                            (cell_part == 1) &
                            (inner_part == 0)
                    )

                    new_fill = (
                            (cell_part == 1) &
                            (~new_outline)
                    )

                    c_mask_patch[new_fill] = cid
                    c_out_patch[new_outline] = cid

        else:
            mask_patch = mask[y_min:y_max, x_min:x_max]
            outline_patch = outline[y_min:y_max, x_min:x_max]

            valid_area_patch = (
                    (temp_mask_patch == 1) &
                    (mask_patch == 0) &
                    (outline_patch == 0)
            )

            mask_patch[valid_area_patch] = free_id

            current_cell_full_patch = (mask_patch == free_id).astype(np.uint8)
            inner_pixels_patch = cv2.erode(current_cell_full_patch, kernel,borderValue=0)

            new_outline_mask_patch = (
                    (current_cell_full_patch == 1) &
                    (inner_pixels_patch == 0)
            )

            mask_patch[new_outline_mask_patch] = 0
            outline_patch[new_outline_mask_patch] = free_id

        if draw_on_all_slices:
            self.update_mask_arrays(mask_3d, outline_3d)

        elif self._image_3d:

            mask_3d[self._slice_id] = mask
            outline_3d[self._slice_id] = outline

            self.update_mask_arrays(mask_3d, outline_3d)

        else:

            self.update_mask_arrays(mask, outline)

        if self._shifting_check_box.selected:
            mapping = await asyncio.to_thread(mask_shifting, self._mask_data)
            self._fluorescence_cache.clear()
            inverse_action = (inverse_action, mapping)
        else:
            inverse_action = (inverse_action, None)

        self._undo_stack.append(inverse_action)
        self._redo_stack.clear()
        self._update_undo_redo_buttons()

        self._confidence_mask_button.tooltip = "Attention, you changed the mask data. Confidence values may be outdated."
        self._confidence_mask_button.update()

        await self.update_mask_image()
        if not self._mask_image.visible:
            self._mask_image.visible = True
            self._mask_image.update()
            self._mask_button.icon_color = ft.Colors.WHITE
            self._mask_button.disabled = False
            self._mask_button.tooltip = "Hide mask"
            self._mask_button.update()
            self._show_id_checkbox.disabled = False
            if self._show_id_checkbox.selected:
                self._show_id_checkbox.icon_color = ft.Colors.WHITE
            else:
                self._show_id_checkbox.icon_color = ft.Colors.WHITE_60
            self._show_id_checkbox.update()

        self._trigger_background_save(is_new_mask)

    def _delete_cell(self, pos: tuple):
        self.page.run_task(self._task_delete_cell, pos)

    async def _task_delete_cell(self, pos):
        lock = await self._get_action_lock()
        async with lock:
            await self._async_delete_cell_3D(pos)

    async def _async_delete_cell_3D(self, pos: tuple):
        # delete the cell in the mask data
        if self._mask_path is None:
            return

        mask = self._mask_data["masks"]
        outline = self._mask_data["outlines"]

        delete_cell_on_all_slices = (
                self._image_3d and
                self._slice_id == -1
        )

        image_dim = "3D" if delete_cell_on_all_slices else ("2D" if not self._image_3d else "2.5D")

        if mask.ndim == 3 and not delete_cell_on_all_slices:
            if self._slice_id < 0:
                raise ValueError("slice_id should be non-negative")
            mask = mask[self._slice_id, :, :]

        if outline.ndim == 3 and not delete_cell_on_all_slices:
            if self._slice_id < 0:
                raise ValueError("slice_id should be non-negative")
            outline = outline[self._slice_id, :, :]

        cell_id = _get_cell_id_from_position(pos, mask)

        if cell_id is None:
            cell_id_outline = _get_cell_id_from_position(pos, outline)
            if cell_id_outline is None:
                return
            cell_id = cell_id_outline

        unique_ids = np.unique(cell_id)
        unique_ids = unique_ids[unique_ids != 0]

        if len(unique_ids) == 0:
            return

        await self._remove_cell_from_confidence_mask(cell_id)

        mask_data = self._mask_data["masks"]
        outline_data = self._mask_data["outlines"]

        mask_height, mask_width = mask.shape[-2], mask.shape[-1]
        padding = 3

        if not self._image_3d:
            y_min, y_max, x_min, x_max = _numba_bbox_for_ids_2d(mask_data, outline_data, unique_ids)
            y_min = max(0, y_min - padding)
            x_min = max(0, x_min - padding)
            y_max = min(mask_height, y_max + padding)
            x_max = min(mask_width, x_max + padding)
            old_patch = self._mask_data["masks"][y_min:y_max, x_min:x_max]
            contiguos_patch = np.ascontiguousarray(old_patch)
            compressed_patch = lz4.frame.compress(contiguos_patch)

            patch_shape = contiguos_patch.shape
            inverse_action = ("restore_state", (False, y_min, x_min, compressed_patch,patch_shape))
            mask_patch = self._mask_data["masks"][y_min:y_max, x_min:x_max]
            outline_patch = self._mask_data["outlines"][y_min:y_max, x_min:x_max]
            _numba_delete_ids_inplace_2d(mask_patch, outline_patch, unique_ids)

        else:
            if delete_cell_on_all_slices:
                z_min, z_max, y_min, y_max, x_min, x_max = _numba_bbox_for_ids_3d(mask_data, outline_data, unique_ids)
                y_min = max(0, y_min - padding)
                x_min = max(0, x_min - padding)
                y_max = min(mask_height, y_max + padding)
                x_max = min(mask_width, x_max + padding)
                old_patch = self._mask_data["masks"][z_min:z_max, y_min:y_max, x_min:x_max]
                contiguos_patch = np.ascontiguousarray(old_patch)
                compressed_patch = lz4.frame.compress(contiguos_patch)

                patch_shape = contiguos_patch.shape
                inverse_action = ("restore_state", (True, z_min, y_min, x_min, compressed_patch, patch_shape))
                mask_patch = self._mask_data["masks"][z_min:z_max, y_min:y_max, x_min:x_max]
                outline_patch = self._mask_data["outlines"][z_min:z_max, y_min:y_max, x_min:x_max]
                _numba_delete_ids_inplace_3d(mask_patch, outline_patch, unique_ids)
            else:
                z_min = self._slice_id
                z_max = self._slice_id+1
                y_min, y_max, x_min, x_max = _numba_bbox_for_ids_2d(mask_data[self._slice_id], outline_data[self._slice_id], unique_ids)
                y_min = max(0, y_min - padding)
                x_min = max(0, x_min - padding)
                y_max = min(mask_height, y_max + padding)
                x_max = min(mask_width, x_max + padding)
                old_patch = self._mask_data["masks"][z_min:z_max, y_min:y_max, x_min:x_max]
                contiguos_patch = np.ascontiguousarray(old_patch)
                compressed_patch = lz4.frame.compress(contiguos_patch)

                patch_shape = contiguos_patch.shape
                inverse_action = ("restore_state", (True, z_min, y_min, x_min, compressed_patch, patch_shape))
                mask_patch = self._mask_data["masks"][z_min:z_max, y_min:y_max, x_min:x_max]
                outline_patch = self._mask_data["outlines"][z_min:z_max, y_min:y_max, x_min:x_max]

                single_id_arr = np.array([cell_id], dtype=np.uint16)
                _numba_delete_ids_inplace_3d(mask_patch, outline_patch, single_id_arr)

        # delete saved fluorescence cache, if cell is deleted
        cache_2d = self._fluorescence_cache.fluorescence_cache.get(image_dim, {})
        slice_cache = cache_2d.get(self._channel_id, {})

        for cid in unique_ids:
            condition = (
                    (
                            self._slice_id in slice_cache
                            and cid in slice_cache[self._slice_id]
                    )
                    or (
                            None in slice_cache
                            and cid in slice_cache[None]
                    )
            )
            if condition:
                self._fluorescence_cache.fluorescence_cache[image_dim][self._channel_id][
                    self._slice_id if self._slice_id != -1 else None].pop(cid)

        if self._shifting_check_box.selected:
            mapping = await asyncio.to_thread(mask_shifting, self._mask_data)
            self._fluorescence_cache.clear()
            inverse_action = (inverse_action, mapping)
        else:
            inverse_action = (inverse_action, None)
        self._undo_stack.append(inverse_action)
        self._redo_stack.clear()
        self._update_undo_redo_buttons()

        await self.update_mask_image()
        self._trigger_background_save()

    def _trigger_background_save(self, is_new_mask=False):
        current_path = self._mask_path
        current_data = self._mask_data
        self.page.run_task(self._save_async, current_path, current_data, is_new_mask)

    async def _save_async(self, current_path, current_data, is_new_mask):
        if current_path is None or current_data is None:
            return

        if self._save_lock is None:
            self._save_lock = asyncio.Lock()

        data_copy = copy.deepcopy(current_data)

        async with self._save_lock:
            try:
                await asyncio.to_thread(np.save, current_path, data_copy, allow_pickle=True)
            except Exception as e:
                if self._error_manager is not None:
                    self._error_manager.log_and_show("Error saving the mask data!", e)
                return


        await self.on_mask_change(self._image_id, is_new_mask)

    def delete_mask(self):
        def cancel_dialog(a):
            cupertino_alert_dialog.open = False
            a.control.page.update()

        def ok_dialog(a):
            cupertino_alert_dialog.open = False
            a.control.page.update()
            self.reset_mask()

        cupertino_alert_dialog = ft.CupertinoAlertDialog(
            title=ft.Text("Delete Entire Mask"),
            content=ft.Text("Are you sure you want to delete all drawn cells on this image?\n\n"
                            "The underlying mask file will be deleted. "
                            "You can always start over by drawing new cells, but the current state cannot be recovered with undo operations."),
            actions=[
                ft.CupertinoDialogAction(
                    "Cancel", default=True, on_click=cancel_dialog
                ),
                ft.CupertinoDialogAction("Ok", destructive=True, on_click=lambda a: ok_dialog(a)),
            ],
        )
        self.page.overlay.append(cupertino_alert_dialog)
        cupertino_alert_dialog.open = True
        self.page.update()

    async def redo_stack(self, e):
        lock = await self._get_action_lock()
        async with lock:
            if len(self._redo_stack) == 0:
                return

            redo = self._redo_stack.pop()
            action = redo[0]

            mapping = redo[1]
            if mapping is not None and len(mapping) > 0:
                max_in_mask = self._mask_data["outlines"].max()
                max_in_mapping = max(mapping.keys())
                max_id = max(max_in_mask, max_in_mapping)
                lookup = np.arange(max_id + 1, dtype=np.uint16)

                for old, new in mapping.items():
                    lookup[old] = new

                self._mask_data["masks"] = lookup[self._mask_data["masks"]]
                self._mask_data["outlines"] = lookup[self._mask_data["outlines"]]

            if action[0] == "restore_state":
                data = action[1]
                is_3d = data[0]

                if not is_3d:
                    _, y_start, x_start, compressed_patch, patch_shape = data

                    decompressed_bytes = lz4.frame.decompress(compressed_patch)
                    old_mask = np.frombuffer(decompressed_bytes, dtype=np.uint16).reshape(patch_shape)
                    old_outline = get_outline_from_mask(old_mask)

                    redo_patch = np.ascontiguousarray(self._mask_data["masks"][
                        y_start: y_start + old_mask.shape[0], x_start: x_start + old_mask.shape[1]])
                    redo_compressed = lz4.frame.compress(redo_patch)

                    self._mask_data["masks"][
                        y_start: y_start + old_mask.shape[0], x_start: x_start + old_mask.shape[1]] = old_mask
                    self._mask_data["outlines"][
                        y_start: y_start + old_outline.shape[0], x_start: x_start + old_outline.shape[1]] = old_outline

                    inverse = ("restore_state", (False, y_start, x_start, redo_compressed,patch_shape))
                else:
                    _, z_start, y_start, x_start, compressed_patch, patch_shape = data

                    decompressed_bytes = lz4.frame.decompress(compressed_patch)
                    old_mask = np.frombuffer(decompressed_bytes, dtype=np.uint16).reshape(patch_shape)
                    old_outline = get_outline_from_mask(old_mask)

                    redo_patch = np.ascontiguousarray(self._mask_data["masks"][
                        z_start: z_start + old_mask.shape[0], y_start: y_start + old_mask.shape[1], x_start: x_start +
                                                                                                             old_mask.shape[
                                                                                                                 2]])
                    redo_compressed = lz4.frame.compress(redo_patch)

                    self._mask_data["masks"][
                        z_start: z_start + old_mask.shape[0], y_start: y_start + old_mask.shape[1], x_start: x_start +
                                                                                                             old_mask.shape[
                                                                                                                 2]] = old_mask
                    self._mask_data["outlines"][
                        z_start: z_start + old_outline.shape[0], y_start: y_start + old_outline.shape[
                            1], x_start: x_start + old_outline.shape[2]] = old_outline

                    inverse = ("restore_state", (True, z_start, y_start, x_start, redo_compressed,patch_shape))

                self._undo_stack.append((inverse, mapping))

                await self.update_mask_image()
                self._trigger_background_save()

            else:
                raise KeyError("no valid action for redo button")

            self._update_undo_redo_buttons()
        gc.collect()

    async def undo_stack(self, e):
        lock = await self._get_action_lock()
        async with lock:
            if len(self._undo_stack) == 0:
                return

            undo = self._undo_stack.pop()
            action = undo[0]

            mapping = undo[1]

            if mapping is not None and len(mapping) > 0:
                inverse_map = {new: old for old, new in mapping.items()}
                max_in_mask = self._mask_data["outlines"].max()
                max_in_mapping = max(inverse_map.keys()) if inverse_map else 0
                max_id = max(max_in_mask, max_in_mapping)

                lookup = np.arange(max_id + 1, dtype=np.uint16)

                for new, old in inverse_map.items():
                    lookup[new] = old

                self._mask_data["masks"] = lookup[self._mask_data["masks"]]
                self._mask_data["outlines"] = lookup[self._mask_data["outlines"]]

            if action[0] == "restore_state":
                data = action[1]
                is_3d = data[0]

                if not is_3d:
                    _, y_start, x_start, compressed_patch, patch_shape = data

                    decompressed_bytes = lz4.frame.decompress(compressed_patch)
                    old_mask = np.frombuffer(decompressed_bytes, dtype=np.uint16).reshape(patch_shape)
                    old_outline = get_outline_from_mask(old_mask)

                    redo_patch = np.ascontiguousarray(self._mask_data["masks"][
                        y_start: y_start + old_mask.shape[0], x_start: x_start + old_mask.shape[1]])

                    redo_compressed = lz4.frame.compress(redo_patch)
                    self._mask_data["masks"][
                        y_start: y_start + old_mask.shape[0], x_start: x_start + old_mask.shape[1]] = old_mask
                    self._mask_data["outlines"][
                        y_start: y_start + old_outline.shape[0], x_start: x_start + old_outline.shape[1]] = old_outline

                    inverse = ("restore_state", (False, y_start, x_start, redo_compressed,patch_shape))
                else:
                    _, z_start, y_start, x_start, compressed_patch, patch_shape = data

                    decompressed_bytes = lz4.frame.decompress(compressed_patch)
                    old_mask = np.frombuffer(decompressed_bytes, dtype=np.uint16).reshape(patch_shape)
                    old_outline = get_outline_from_mask(old_mask)

                    redo_patch = np.ascontiguousarray(self._mask_data["masks"][
                        z_start: z_start + old_mask.shape[0], y_start: y_start + old_mask.shape[1], x_start: x_start +
                                                                                                             old_mask.shape[
                                                                                                                 2]])
                    redo_compressed = lz4.frame.compress(redo_patch)
                    self._mask_data["masks"][
                        z_start: z_start + old_mask.shape[0], y_start: y_start + old_mask.shape[1], x_start: x_start +
                                                                                                             old_mask.shape[
                                                                                                                 2]] = old_mask
                    self._mask_data["outlines"][
                        z_start: z_start + old_outline.shape[0], y_start: y_start + old_outline.shape[
                            1], x_start: x_start + old_outline.shape[2]] = old_outline

                    inverse = ("restore_state", (True, z_start, y_start, x_start, redo_compressed,patch_shape))

                self._redo_stack.append((inverse, mapping))

                await self.update_mask_image()
                self._trigger_background_save()

            else:
                raise KeyError("no valid action for undo button")

            self._update_undo_redo_buttons()
        gc.collect()

    def show_ids_and_value(self, pos: tuple):
        if self._mask_path is None or self._mask_button.icon_color == ft.Colors.WHITE_60 or self._mask_button.icon_color == ft.Colors.BLACK_12:
            return

        mask = self._mask_data["masks"]

        # if hovered over cell, get cell id
        cell_id = _get_cell_id_from_position(pos, mask)

        if cell_id is None or cell_id == 0:
            self._id_info.visible = False
            self._id_info.update()
            return

        # load fluorescence value from cache

        cell_value = self._fluorescence_cache.get_fluorescence_value(cell_id, mask,
                                                                     self._image_cache.get_image(
                                                                         self._main_paths[self._image_id][
                                                                             self._channel_id]), "2D", self._channel_id,
                                                                     self._slice_id)

        # show id and value in canvas
        if self._show_id_checkbox.selected:
            self._id_info.content.rows = [
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(f"{cell_id}", color=ft.Colors.WHITE)),
                        ft.DataCell(ft.Text(f"{cell_value:.2f}", color=ft.Colors.WHITE)),
                    ]
                ),
            ]
            self._id_info.visible = True
            self._id_info.update()

    def show_ids_and_value_3d(self, pos: tuple):
        if self._mask_path is None or self._mask_button.icon_color == ft.Colors.WHITE_60 or self._mask_button.icon_color == ft.Colors.BLACK_12:
            return

        mask = self._mask_data["masks"]

        if mask.ndim == 3 and self._user_2_5d:
            if self._slice_id < 0:
                raise ValueError("slice_id should be non-negative")
            slice_mask = mask[self._slice_id, :, :]
            cell_id = _get_cell_id_from_position(pos, slice_mask)
            if cell_id is None or cell_id == 0:
                self._id_info.visible = False
                self._id_info.update()
                return

            cell_value = self._fluorescence_cache.get_fluorescence_value(cell_id, mask,
                                                                         self._image_cache.get_image(
                                                                             self._main_paths[self._image_id][
                                                                                 self._channel_id]), "2.5D",
                                                                         self._channel_id, self._slice_id)
            values = [ft.DataRow(
                cells=[
                    ft.DataCell(ft.Text(f"{cell_id}", color=ft.Colors.WHITE)),
                    ft.DataCell(ft.Text(f"{cell_value:.2f}", color=ft.Colors.WHITE)),
                ]
            )]
        else:
            cell_id = _get_cell_id_from_position(pos, mask)

            cell_id = np.unique(cell_id)
            values = []
            for cellid in cell_id:
                if cellid != 0:
                    cell_value = self._fluorescence_cache.get_fluorescence_value(cellid, mask,
                                                                                 self._image_cache.get_image(
                                                                                     self._main_paths[self._image_id][
                                                                                         self._channel_id]), "3D",
                                                                                 self._channel_id, self._slice_id)

                    values.append(
                        ft.DataRow(
                            cells=[
                                ft.DataCell(ft.Text(f"{cellid}", color=ft.Colors.WHITE)),
                                ft.DataCell(ft.Text(f"{cell_value:.2f}", color=ft.Colors.WHITE)),
                            ]
                        )
                    )
            if len(values) == 0:
                self._id_info.visible = False
                self._id_info.update()
                return

        if self._show_id_checkbox.selected:
            self._id_info.content.rows = values

            self._id_info.visible = True
            self._id_info.update()

    def _handle_show_ids(self, pos: tuple):
        if self._image_3d:
            self.show_ids_and_value_3d(pos)
        else:
            self.show_ids_and_value(pos)

    def disable_editing_without_update(self):
        self._edit_allowed = False
        self._edit_button.icon_color = ft.Colors.BLACK_12
        self._edit_button.disabled = True
        self.drawing_tool.deactivate_drawing()
        self._delete_button.icon_color = ft.Colors.BLACK_12
        self._delete_button.disabled = True
        self.drawing_tool.deactivate_delete()
        self._redo_button.disabled = True
        self._undo_button.disabled = True
        self._redo_button.icon_color = ft.Colors.BLACK_12
        self._undo_button.icon_color = ft.Colors.BLACK_12
        self._delete_mask_button.icon_color = ft.Colors.BLACK_12
        self._delete_mask_button.disabled = True

    def reset_mask(self):
        if self._mask_path is not None:
            if os.path.exists(self._mask_path):
                try:
                    os.remove(self._mask_path)
                except Exception as e:
                    if self._error_manager is not None:
                        self._error_manager.log_and_show("Failed to delete the mask file.", e)
                    return
            if self._mask_paths and self._image_id in self._mask_paths:
                self._mask_paths[self._image_id].pop(self._seg_channel_id, None)
            self._mask_path = None
            self._mask_data = None
            self._redo_stack.clear()
            self._undo_stack.clear()
            self._redo_button.disabled = True
            self._undo_button.disabled = True
            self._redo_button.icon_color = ft.Colors.BLACK_12
            self._undo_button.icon_color = ft.Colors.BLACK_12
            self._redo_button.update()
            self._undo_button.update()
            self._show_id_checkbox.disabled = True
            self._show_id_checkbox.icon_color = ft.Colors.BLACK_12
            self._show_id_checkbox.selected = False
            self.drawing_tool.deactivate_cell_info()
            self._id_info.visible = False
            self._id_info.update()
            self._show_id_checkbox.update()
            self.mask_number.value = "0"
            self.mask_number.update()
            self.page.run_task(self.update_mask_image)
            self.page.run_task(self.on_mask_change, self._image_id, True)

    def check_edit_allowed(self):
        if self._edit_allowed and not (
                self._image_id is None or self._seg_channel_id is None or not self._image_id in self._main_paths or not self._seg_channel_id in
                                                                                                                        self._main_paths[
                                                                                                                            self._image_id]):
            return True
        else:
            return False

    async def _get_action_lock(self):
        if self._action_lock is None:
            self._action_lock = asyncio.Lock()
        return self._action_lock

    def _update_undo_redo_buttons(self):
        self._undo_button.disabled = len(self._undo_stack) == 0
        self._undo_button.icon_color = ft.Colors.WHITE_60 if len(self._undo_stack) > 0 else ft.Colors.BLACK_12
        self._undo_button.update()

        self._redo_button.disabled = len(self._redo_stack) == 0
        self._redo_button.icon_color = ft.Colors.WHITE_60 if len(self._redo_stack) > 0 else ft.Colors.BLACK_12
        self._redo_button.update()

    def _generate_confidence_mask(self, data):
        """
        Generates a dashedConfidence-Overlay for the current
        segmentation mask.
        data: The current segmentation mask data.
        """
        masks = data["masks"]
        outlines = data["outlines"]
        dP = np.asarray(data["flows"][4][:2], dtype=np.float32)
        flow_threshold= 0.0 if ImageEditingView._eval_without_threshold else ImageEditingView._flow_threshold
        low_conf_threshold =ImageEditingView._low_conf_threshold
        print("flow_threshold", flow_threshold)
        print("Mask shape:", masks.shape)
        print("Mask ndim:", masks.ndim)
        print("Mask dtype:", masks.dtype)
        print("Mask unique IDs:",np.unique(masks))

        cell_ids = np.unique(masks)
        cell_ids = cell_ids[cell_ids > 0]

        errors_by_id = {}

        for cell_id in cell_ids:
            # Temporäre Maske nur für diese Zelle
            single_mask = (masks == cell_id).astype(np.int32)

            try:
                errors, _ = dynamics.flow_error(
                    single_mask,
                    dP,
                    device=torch.device("cpu"),
                )

                errors = np.asarray(errors).ravel()

                if errors.size > 0:
                    errors_by_id[int(cell_id)] = float(errors[0])

            except (ValueError, IndexError) as e:
                print(f"Unable to calculate flow error for {cell_id}: {e}")

        if masks.ndim != 2:
            raise ValueError(
                "Flow values can only be calculated for a 2D mask"
            )


        # distingush error cells
        low_confidence_ids = [
            cell_id for cell_id, error in errors_by_id.items()
            if error > flow_threshold
        ]
        middle_confidence_ids = [
            cell_id for cell_id, error in errors_by_id.items()
            if flow_threshold >= error > low_conf_threshold
        ]

        high_confidence_ids=[
            cell_id for cell_id, error in errors_by_id.items()
            if error <= low_conf_threshold
        ]

        for cell_id, error in sorted(errors_by_id.items()):
            if error > flow_threshold:
                confidence = "LOW"
            elif error > low_conf_threshold:
                confidence = "MIDDLE"
            else:
                confidence = "HIGH"

            print(
                f"Cell ID: {cell_id}, "
                f"Flow Error: {error:.4f}, "
                f"Confidence: {confidence}"
            )

        print("Zellen unter Flow-Threshold:", high_confidence_ids)
        print("Zellen in der mitte:", middle_confidence_ids)
        print("Zellen über Flow-Threshold:", low_confidence_ids)

        # Vorläufige IDs zum Testen; später durch die berechneten IDs ersetzen.
        #low_confidence_ids = [2, 5, 9]
        #high_confidence_ids = [1, 3, 4]

        def create_slice_overlay(mask_slice):
            #low confidence ids are dashed in orange
            low_overlay = self.create_dashed_mask(
                mask_slice,
                low_confidence_ids,
                color=(0, 165, 255), #orange
            )

            middle_overlay = self.create_dashed_mask(
                mask_slice,
                middle_confidence_ids,
                color=(50, 205, 50),#grün
            )

            high_overlay = self.create_dashed_mask(
                mask_slice,
                high_confidence_ids,
                color=(55, 85, 125),#dark blue
            )

            overlay = low_overlay.copy()
            high_pixels = high_overlay[:, :, 3] > 0
            middle_pixels= middle_overlay[:, :, 3] > 0
            overlay[high_pixels] = high_overlay[high_pixels]
            overlay[middle_pixels] = middle_overlay[middle_pixels]

            return overlay

        # Für 2D-Masken direkt ein Overlay erstellen.
        if masks.ndim == 2:
            overlay = create_slice_overlay(masks)

        # Für 3D-Masken ein Overlay für jeden Slice erstellen.
        elif masks.ndim == 3:
            overlay = np.stack(
                [create_slice_overlay(mask_slice) for mask_slice in masks],
                axis=0,
            )

        else:
            raise ValueError(f"Unknown mask shape: {masks.shape}")

        return {
            "masks": masks.copy(),
            "outlines": outlines.copy(),
            "overlay": overlay,
            "low_confidence_ids": low_confidence_ids,
            "middle_confidence_ids": middle_confidence_ids,
            "high_confidence_ids": high_confidence_ids,
        }
    def _generate_confidence_mask_3D(self, data):
        from cellpose import dynamics

        """
        Generates a dashed confidence overlay for 2D and 3D segmentation masks.

        For 3D masks, cells with the same cell_id are treated as one cell
        across all Z-slices, regardless of spatial connectivity.
        """

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        masks = np.asarray(data["masks"])
        outlines = data["outlines"]
        flows = data["flows"]

        flow_threshold = 0.4

        def process_slice(mask_slice, flow_slice):
            mask_slice = np.asarray(mask_slice)
            # Die beiden XY-Flow-Komponenten für diesen Slice
            dP = np.asarray(flow_slice)[:2]

            cell_ids = np.unique(mask_slice)
            cell_ids = cell_ids[cell_ids > 0].astype(int)

            low_confidence_ids = []
            high_confidence_ids = []
            # Index = Original-ID - 1, NaN = Zelle kommt in diesem Slice nicht vor
            errors = np.full(cell_ids.max() if cell_ids.size else 0, np.nan)

            if cell_ids.size:
                # flow_error braucht lückenlose IDs 1..N
                relabeled = np.searchsorted(cell_ids, mask_slice) + 1
                relabeled[mask_slice == 0] = 0

                slice_errors, _ = dynamics.flow_error(
                    relabeled.astype(np.int32), dP, device=device
                )

                for cell_id, error in zip(cell_ids, slice_errors):
                    errors[cell_id - 1] = error
                    if error > flow_threshold:
                        low_confidence_ids.append(int(cell_id))
                    else:
                        high_confidence_ids.append(int(cell_id))

            low_overlay = self.create_dashed_mask(
                mask_slice,
                low_confidence_ids,
                color=(255, 165, 0),  # Orange
            )

            high_overlay = self.create_dashed_mask(
                mask_slice,
                high_confidence_ids,
                color=(0, 255, 255),  # Cyan
            )

            overlay = low_overlay.copy()
            high_pixels = high_overlay[:, :, 3] > 0
            overlay[high_pixels] = high_overlay[high_pixels]

            return (
                overlay,
                low_confidence_ids,
                high_confidence_ids,
                errors,
            )

        # Flow-Daten aus der gespeicherten Cellpose-Datei
        saved_flows = np.asarray(flows[4])

        if masks.ndim == 2:
            overlay, low_ids, high_ids, errors = process_slice(masks, saved_flows)

            return {
                "masks": masks.copy(),
                "outlines": outlines.copy(),
                "overlay": overlay,
                "low_confidence_ids": low_ids,
                "high_confidence_ids": high_ids,
                "flow_errors": errors,
            }

        elif masks.ndim == 3:
            overlays = []
            low_ids_by_slice = []
            high_ids_by_slice = []
            errors_by_slice = []

            for z, mask_slice in enumerate(masks):
                # saved_flows hat die Form (3, Z, H, W): dy, dx, cellprob
                flow_slice = saved_flows[:2, z]

                overlay, low_ids, high_ids, errors = process_slice(
                    mask_slice,
                    flow_slice,
                )

                overlays.append(overlay)
                low_ids_by_slice.append(low_ids)
                high_ids_by_slice.append(high_ids)
                errors_by_slice.append(errors)

            return {
                "masks": masks.copy(),
                "outlines": outlines.copy(),
                "overlay": np.stack(overlays, axis=0),
                "low_confidence_ids": low_ids_by_slice,
                "high_confidence_ids": high_ids_by_slice,
                "flow_errors": errors_by_slice,
            }

        else:
            raise ValueError(f"Unerwartete Maskenform: {masks.shape}")


    def _save_confidence_mask(self, img_id, seg_channel_id, confidence_data):
        path = self._get_confidence_mask_path(img_id, seg_channel_id)

        if path is None:
            raise ValueError("No valid path error.")

        path.parent.mkdir(parents=True, exist_ok=True)

        np.save(path, confidence_data, allow_pickle=True)

        return path

    def _get_confidence_mask_path(self, img_id, seg_channel_id):

        # if path is already there
        if (self._confidence_mask_paths is not None
                and img_id in self._confidence_mask_paths
                and seg_channel_id in self._confidence_mask_paths[img_id]):

            return Path(self._confidence_mask_paths[img_id][seg_channel_id])

        # get path of image
        image_path = self._main_paths.get(img_id, {}).get(seg_channel_id)

        if image_path is None:
            return None

        image_path = Path(image_path)

        # Separater Unterordner neben der Originaldatei
        confidence_dir = image_path.parent / "confidence_masks"
        confidence_dir.mkdir(parents=True, exist_ok=True)

        # Eindeutiger Dateiname aus dem Originaldateinamen
        confidence_path = (confidence_dir / f"{image_path.stem}_confidence.npy")

        return confidence_path

    def create_dashed_mask(
            self,
            masks: np.ndarray,
            cell_ids: list[int],
            color: tuple[int, int, int] = (255, 255, 0),
            thickness: int = 3,
            spacing: int = 12,
            alpha: int = 200,
    ) -> np.ndarray:
        """
        Generates transparent RGBA-Overlay with dashed
        lines for the list of cell ids

        masks: Segmentation mask with 0 background.
        cell_ids: IDs that should be dashed.
        color: RGB-color.
        thickness: Line thickness.
        spacing: Distance between the single lines.
        alpha: Transparency of lines (0-255).
        """
        height, width = masks.shape[:2]

        overlay = np.zeros((height, width, 4), dtype=np.uint8)
        pattern = np.zeros((height, width), dtype=np.uint8)

        #create dashed lines over the whole image
        for offset in range(-height, width, spacing):
            cv2.line(
                pattern,
                (offset, 0),
                (offset + height, height),
                255,
                thickness,
                cv2.LINE_8,
            )

        # identify the pixels that should be dashed
        selected = np.isin(masks, cell_ids)
        visible = (pattern > 0) & selected

        overlay[visible, 0] = color[0]
        overlay[visible, 1] = color[1]
        overlay[visible, 2] = color[2]
        overlay[visible, 3] = alpha

        return overlay

    def update_mask_arrays(self,masks: np.ndarray, outlines: np.ndarray):
        if self._mask_data is None:
            self._mask_data = {}

        self._mask_data["masks"] = masks
        self._mask_data["outlines"] = outlines

    async def _remove_cell_from_confidence_mask(
            self,
            cell_id: int,
    ) -> None:


        img_id = self._image_id
        seg_channel_id = self._seg_channel_id

        confidence_path = self._get_confidence_mask_path(
            img_id, seg_channel_id
        )

        if self._confidence_mask_data is None or self._confidence_mask_path != confidence_path:
            if confidence_path is None or not confidence_path.exists():
                return

            self._confidence_mask_data = await asyncio.to_thread(
                _load_mask_data, confidence_path
            )
            self._confidence_mask_path = confidence_path

        if self._confidence_mask_data is None:
            return

        overlay = self._confidence_mask_data.get("overlay")
        if overlay is None:
            return

        if self._mask_data is None:
            print("Please load segmentation mask.")
            return

        masks = np.asarray(self._mask_data["masks"])
        outlines = np.asarray(self._mask_data["outlines"])

        # Zellpixel über das gesamte 3D-Volumen entfernen
        if masks.ndim == 2:
            # 2D: cell_id ist ein einzelner Integer
            deleted_pixels = masks == int(cell_id)

            if outlines.shape == masks.shape:
                deleted_pixels |= outlines == int(cell_id)

        elif masks.ndim == 3:
            cell_ids = np.asarray(cell_id)

            deleted_pixels = np.isin(masks, cell_ids)

            # Konturen nur berücksichtigen, wenn ihre Dimensionen passen
            if outlines.shape == masks.shape:
                deleted_pixels |= np.isin(outlines, cell_ids)

        else:
            raise ValueError(f"Unexpected mask dimensions: {masks.shape}")


        # Gestrichelte Confidence-Markierungen entfernen
        overlay[deleted_pixels] = 0

        self._confidence_mask_data["overlay"] = overlay

        await asyncio.to_thread(
            self._save_confidence_mask,
            img_id,
            seg_channel_id,
            self._confidence_mask_data,
        )

        if self._confidence_mask_button.icon_color == ft.Colors.WHITE:
            await self._load_confidence_mask_image(
                img_id,
                seg_channel_id,
            )
        else:
            self._confidence_mask_image.visible = False
            self._confidence_mask_image.update()

