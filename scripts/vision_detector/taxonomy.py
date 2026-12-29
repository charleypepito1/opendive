"""Canonical 28-class UI visual taxonomy and pure-PIL synthetic desktop/icon/target generator.

Generates realistic Light & Dark desktop chrome, browser toolbars, media controls, toggle switches,
thumbnails, and Aim Trainer bullseye targets with exact COCO & YOLO bounding-box labels so the
Colab A100 training kit can mix OpenDive-specific icons/games with ScreenSpot/WaveUI/OS-Atlas.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# Canonical 28-class universal UI & game-target visual taxonomy (kept in sync with gbuffer_vision_onnx.py).
UI_VISUAL_CLASSES: tuple[str, ...] = (
    "icon_play", "icon_pause", "icon_fullscreen", "icon_volume", "icon_settings",
    "icon_close", "icon_back", "icon_forward", "icon_refresh", "icon_search",
    "icon_menu", "icon_home", "icon_profile", "icon_share", "icon_like",
    "icon_bookmark", "icon_download", "icon_upload", "icon_send", "icon_attach",
    "icon_mic", "icon_camera", "icon_add", "button_unlabeled", "input_box",
    "toggle_switch", "thumbnail", "target_marker",
)

CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(UI_VISUAL_CLASSES)}


def _draw_icon_glyph(draw: ImageDraw.ImageDraw, kind: str, box: tuple[int, int, int, int], fg: tuple[int, int, int], bg: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = max(4, min(x2 - x1, y2 - y1) // 2 - 2)
    if kind == "icon_play":
        draw.polygon([(cx - r // 2, cy - r + 2), (cx - r // 2, cy + r - 2), (cx + r - 1, cy)], fill=fg)
    elif kind == "icon_pause":
        w = max(2, r // 3)
        draw.rectangle((cx - r + 2, cy - r + 2, cx - r + 2 + w, cy + r - 2), fill=fg)
        draw.rectangle((cx + r - 2 - w, cy - r + 2, cx + r - 2, cy + r - 2), fill=fg)
    elif kind == "icon_fullscreen":
        s = max(3, r // 2)
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px, py = cx + dx * (r - 1), cy + dy * (r - 1)
            draw.line([(px, py), (px - dx * s, py)], fill=fg, width=2)
            draw.line([(px, py), (px, py - dy * s)], fill=fg, width=2)
    elif kind == "icon_close":
        draw.line([(cx - r + 3, cy - r + 3), (cx + r - 3, cy + r - 3)], fill=fg, width=2)
        draw.line([(cx + r - 3, cy - r + 3), (cx - r + 3, cy + r - 3)], fill=fg, width=2)
    elif kind == "icon_settings":
        draw.ellipse((cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2), outline=fg, width=2)
        draw.ellipse((cx - r // 2 + 1, cy - r // 2 + 1, cx + r // 2 - 1, cy + r // 2 - 1), fill=bg, outline=fg, width=1)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            tx, ty = int(cx + math.cos(rad) * r), int(cy + math.sin(rad) * r)
            draw.rectangle((tx - 1, ty - 1, tx + 1, ty + 1), fill=fg)
    elif kind == "icon_search":
        sr = max(3, r - 3)
        draw.ellipse((cx - sr - 1, cy - sr - 1, cx + sr - 3, cy + sr - 3), outline=fg, width=2)
        draw.line([(cx + sr // 2 - 1, cy + sr // 2 - 1), (cx + r - 1, cy + r - 1)], fill=fg, width=2)
    elif kind == "icon_menu":
        for dy in (-r + 4, 0, r - 4):
            draw.line([(cx - r + 2, cy + dy), (cx + r - 2, cy + dy)], fill=fg, width=2)
    elif kind == "icon_back":
        draw.line([(cx + r - 3, cy), (cx - r + 3, cy)], fill=fg, width=2)
        draw.line([(cx - r + 3, cy), (cx - 1, cy - r // 2 - 1)], fill=fg, width=2)
        draw.line([(cx - r + 3, cy), (cx - 1, cy + r // 2 + 1)], fill=fg, width=2)
    elif kind == "icon_forward":
        draw.line([(cx - r + 3, cy), (cx + r - 3, cy)], fill=fg, width=2)
        draw.line([(cx + r - 3, cy), (cx + 1, cy - r // 2 - 1)], fill=fg, width=2)
        draw.line([(cx + r - 3, cy), (cx + 1, cy + r // 2 + 1)], fill=fg, width=2)
    elif kind == "icon_refresh":
        draw.arc((cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2), 30, 320, fill=fg, width=2)
    elif kind == "icon_volume":
        draw.polygon([(cx - r + 2, cy - r // 3), (cx - 1, cy - r // 3), (cx + r // 2, cy - r + 3), (cx + r // 2, cy + r - 3), (cx - 1, cy + r // 3), (cx - r + 2, cy + r // 3)], fill=fg)
    elif kind == "icon_home":
        draw.polygon([(cx, cy - r + 2), (cx - r + 2, cy), (cx + r - 2, cy)], fill=fg)
        draw.rectangle((cx - r + 4, cy, cx + r - 4, cy + r - 2), fill=fg)
    elif kind == "icon_profile":
        draw.ellipse((cx - r // 2, cy - r + 2, cx + r // 2, cy - 1), fill=fg)
        draw.pieslice((cx - r + 2, cy, cx + r - 2, cy + r + 3), 180, 360, fill=fg)
    elif kind == "icon_add":
        draw.line([(cx - r + 3, cy), (cx + r - 3, cy)], fill=fg, width=2)
        draw.line([(cx, cy - r + 3), (cx, cy + r - 3)], fill=fg, width=2)
    elif kind == "icon_send":
        draw.polygon([(cx - r + 2, cy - r + 3), (cx + r - 2, cy), (cx - r + 2, cy + r - 3), (cx - r // 3, cy)], fill=fg)
    elif kind == "icon_like":
        draw.rectangle((cx - r + 3, cy - 1, cx + r - 3, cy + r - 3), fill=fg)
        draw.rectangle((cx - 2, cy - r + 3, cx + 3, cy), fill=fg)
    elif kind == "icon_bookmark":
        draw.polygon([(cx - r + 4, cy - r + 2), (cx + r - 4, cy - r + 2), (cx + r - 4, cy + r - 2), (cx, cy + r // 3), (cx - r + 4, cy + r - 2)], fill=fg)
    elif kind == "icon_download":
        draw.line([(cx, cy - r + 3), (cx, cy + r - 5)], fill=fg, width=2)
        draw.line([(cx - r + 4, cy + r - 3), (cx + r - 4, cy + r - 3)], fill=fg, width=2)
    elif kind == "icon_upload":
        draw.line([(cx, cy - r + 5), (cx, cy + r - 3)], fill=fg, width=2)
        draw.line([(cx - r + 4, cy - r + 3), (cx + r - 4, cy - r + 3)], fill=fg, width=2)
    elif kind == "icon_share":
        draw.ellipse((cx - r + 2, cy - 2, cx - r + 6, cy + 2), fill=fg)
        draw.ellipse((cx + r - 6, cy - r + 2, cx + r - 2, cy - r + 6), fill=fg)
        draw.ellipse((cx + r - 6, cy + r - 6, cx + r - 2, cy + r - 2), fill=fg)
        draw.line([(cx - r + 4, cy), (cx + r - 4, cy - r + 4)], fill=fg, width=1)
        draw.line([(cx - r + 4, cy), (cx + r - 4, cy + r - 4)], fill=fg, width=1)
    elif kind == "icon_attach":
        draw.rounded_rectangle((cx - r // 2, cy - r + 2, cx + r // 2, cy + r - 2), radius=4, outline=fg, width=2)
    elif kind == "icon_mic":
        draw.rounded_rectangle((cx - r // 3, cy - r + 2, cx + r // 3, cy + 2), radius=4, fill=fg)
        draw.arc((cx - r // 2 - 1, cy - 2, cx + r // 2 + 1, cy + r - 3), 0, 180, fill=fg, width=2)
    elif kind == "icon_camera":
        draw.rounded_rectangle((cx - r + 2, cy - r // 2, cx + r - 2, cy + r // 2 + 2), radius=3, outline=fg, width=2)
        draw.ellipse((cx - 3, cy - 2, cx + 3, cy + 4), outline=fg, width=2)
    elif kind == "toggle_switch":
        draw.rounded_rectangle((x1, y1, x2, y2), radius=(y2 - y1) // 2, fill=fg)
        kr = max(4, (y2 - y1) // 2 - 3)
        kx = x2 - kr - 3 if (cx % 2 == 0) else x1 + kr + 3
        draw.ellipse((kx - kr, cy - kr, kx + kr, cy + kr), fill=bg)
    elif kind == "target_marker":
        # Human Benchmark Aim Trainer / bullseye style target.
        for frac, col in ((1.0, fg), (0.68, bg), (0.38, fg)):
            tr = max(3, int(r * frac))
            draw.ellipse((cx - tr, cy - tr, cx + tr, cy + tr), fill=col)
    elif kind == "input_box":
        draw.rounded_rectangle((x1, y1, x2, y2), radius=6, fill=bg, outline=fg, width=2)
    elif kind == "thumbnail":
        draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=fg)
        draw.rectangle((x2 - 38, y2 - 18, x2 - 6, y2 - 5), fill=(20, 20, 20))
    else:
        draw.rounded_rectangle((x1, y1, x2, y2), radius=6, fill=fg)


def render_synthetic_ui_sample(
    rng: random.Random,
    *,
    width: int = 960,
    height: int = 600,
    scene_kind: str | None = None,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Render one synthetic desktop/browser/Aim-Trainer frame + exact COCO-style bbox annotations."""
    dark = rng.random() < 0.60
    scene = scene_kind or rng.choice(("browser_media", "desktop_app", "aim_trainer", "chat_composer"))
    if scene == "aim_trainer":
        bg = rng.choice(((43, 135, 209), (28, 34, 46), (242, 245, 249)))
        fg_icon = (240, 244, 248) if sum(bg) < 420 else (30, 35, 42)
    else:
        bg = (22, 24, 28) if dark else (246, 247, 250)
        fg_icon = (228, 232, 238) if dark else (38, 42, 48)
    bar_bg = (32, 35, 42) if dark else (232, 235, 240)
    accent = rng.choice(((230, 74, 59), (58, 134, 255), (46, 196, 124), (245, 166, 35)))

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    anns: list[dict[str, Any]] = []

    def _add(cls_name: str, x1: int, y1: int, x2: int, y2: int, fg: tuple[int, int, int], box_bg: tuple[int, int, int]) -> None:
        x1c, y1c = max(0, min(width - 8, x1)), max(0, min(height - 8, y1))
        x2c, y2c = max(x1c + 8, min(width, x2)), max(y1c + 8, min(height, y2))
        _draw_icon_glyph(draw, cls_name, (x1c, y1c, x2c, y2c), fg, box_bg)
        anns.append({"category_id": CLASS_TO_ID[cls_name], "category": cls_name, "bbox": [x1c, y1c, x2c - x1c, y2c - y1c]})

    # Top browser / app toolbar.
    draw.rectangle((0, 0, width, 46), fill=bar_bg)
    left_icons = ("icon_back", "icon_forward", "icon_refresh", "icon_home")
    for idx, ic in enumerate(left_icons):
        x0 = 14 + idx * 34
        _add(ic, x0, 11, x0 + 24, 35, fg_icon, bar_bg)
    _add("input_box", 170, 9, width - 190, 37, (110, 118, 128), bg)
    _add("icon_search", width - 180, 11, width - 156, 35, fg_icon, bar_bg)
    _add("icon_settings", width - 108, 11, width - 84, 35, fg_icon, bar_bg)
    _add("icon_profile", width - 72, 11, width - 48, 35, accent, bar_bg)
    _add("icon_close", width - 36, 11, width - 12, 35, fg_icon, bar_bg)

    if scene == "aim_trainer":
        n_targets = rng.randint(1, 3)
        for _ in range(n_targets):
            tr = rng.randint(24, 46)
            tx = rng.randint(90 + tr, width - 90 - tr)
            ty = rng.randint(90 + tr, height - 90 - tr)
            t_col = rng.choice(((255, 255, 255), (235, 68, 56), (250, 204, 21)))
            _add("target_marker", tx - tr, ty - tr, tx + tr, ty + tr, t_col, bg)
    elif scene == "browser_media":
        # Video player + bottom controls + right sidebar thumbnails.
        pw, ph = int(width * 0.64), int(height * 0.56)
        px0, py0 = 28, 68
        draw.rectangle((px0, py0, px0 + pw, py0 + ph), fill=(12, 14, 18))
        ctrl_y = py0 + ph - 34
        _add(rng.choice(("icon_play", "icon_pause")), px0 + 12, ctrl_y, px0 + 36, ctrl_y + 24, (245, 245, 245), (12, 14, 18))
        _add("icon_volume", px0 + 48, ctrl_y, px0 + 72, ctrl_y + 24, (245, 245, 245), (12, 14, 18))
        _add("icon_settings", px0 + pw - 74, ctrl_y, px0 + pw - 50, ctrl_y + 24, (245, 245, 245), (12, 14, 18))
        _add("icon_fullscreen", px0 + pw - 38, ctrl_y, px0 + pw - 14, ctrl_y + 24, (245, 245, 245), (12, 14, 18))
        act_y = py0 + ph + 18
        for idx, ic in enumerate(("icon_like", "icon_share", "icon_download", "icon_bookmark")):
            _add(ic, px0 + idx * 54, act_y, px0 + idx * 54 + 28, act_y + 28, fg_icon, bg)
        sx0 = px0 + pw + 24
        for row in range(3):
            ty0 = py0 + row * 118
            if ty0 + 96 < height - 12:
                thumb_col = (rng.randint(50, 180), rng.randint(50, 180), rng.randint(50, 180))
                _add("thumbnail", sx0, ty0, min(width - 20, sx0 + 190), ty0 + 98, thumb_col, bg)
    elif scene == "chat_composer":
        cy0 = height - 68
        _add("icon_attach", 24, cy0 + 10, 50, cy0 + 36, fg_icon, bar_bg)
        _add("icon_mic", 60, cy0 + 10, 86, cy0 + 36, fg_icon, bar_bg)
        _add("icon_camera", 96, cy0 + 10, 122, cy0 + 36, fg_icon, bar_bg)
        _add("input_box", 136, cy0 + 4, width - 86, cy0 + 42, (120, 128, 140), bg)
        _add("icon_send", width - 72, cy0 + 8, width - 38, cy0 + 40, accent, bg)
    else:
        _add("icon_menu", 18, 66, 44, 92, fg_icon, bg)
        _add("icon_add", 18, 110, 44, 136, accent, bg)
        _add("icon_upload", 18, 154, 44, 180, fg_icon, bg)
        for row in range(3):
            ty = 96 + row * 56
            _add("toggle_switch", 220, ty, 266, ty + 24, accent if row % 2 == 0 else (120, 126, 136), bg)
        _add("button_unlabeled", 220, 290, 320, 326, accent, bg)
    return (img, anns)


def generate_synthetic_coco_split(
    out_dir: Path,
    *,
    num_samples: int = 200,
    seed: int = 42,
) -> Path:
    """Export synthetic UI screens in COCO JSON format for direct YOLOX / RF-DETR training."""
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    coco: dict[str, Any] = {
        "categories": [{"id": idx, "name": name} for idx, name in enumerate(UI_VISUAL_CLASSES)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_id in range(1, num_samples + 1):
        w, h = rng.choice(((960, 600), (1280, 720), (1024, 640)))
        img, anns = render_synthetic_ui_sample(rng, width=w, height=h)
        fname = f"synth_{img_id:05d}.png"
        img.save(images_dir / fname)
        coco["images"].append({"id": img_id, "file_name": fname, "width": w, "height": h})
        for a in anns:
            bx, by, bw, bh = a["bbox"]
            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": a["category_id"],
                "bbox": [bx, by, bw, bh],
                "area": float(bw * bh),
                "iscrowd": 0,
            })
            ann_id += 1
    ann_path = out_dir / "_annotations.coco.json"
    ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    (out_dir / "opendive-ui-detector.json").write_text(
        json.dumps({"classes": list(UI_VISUAL_CLASSES)}, indent=2), encoding="utf-8",
    )
    return ann_path


__all__ = [
    "CLASS_TO_ID",
    "UI_VISUAL_CLASSES",
    "generate_synthetic_coco_split",
    "render_synthetic_ui_sample",
]
