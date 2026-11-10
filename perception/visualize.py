"""Reusable image overlays; experiment plots live in their notebooks."""

import numpy as np
from PIL import Image, ImageDraw
from perception.drawing import colour_for, dashed_rectangle
from perception.types import VISIBLE


def render_overlay(image, objects):
    canvas = image.astype(np.float32).copy()
    for item in objects:
        if getattr(item, "visibility", "visible") not in VISIBLE:
            continue
        mask = item.mask
        if mask is not None:
            canvas[mask] = 0.5 * canvas[mask] + 0.5 * np.asarray(colour_for(item.id))
    result = Image.fromarray(canvas.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    for item in objects:
        color = colour_for(item.id)
        box = tuple(item.box)
        state = getattr(item, "visibility", "visible")
        if state in VISIBLE:
            draw.rectangle(box, outline=color, width=2)
        else:
            dashed_rectangle(draw, box, color)
        label = max(item.scores, key=item.scores.get, default="unknown")
        text = f'{item.id.rsplit(":",1)[-1]} {label} {state}'
        draw.text((max(0, box[0]), max(0, box[1] - 11)), text, fill=color)
    return result
