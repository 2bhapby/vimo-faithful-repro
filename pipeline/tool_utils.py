"""ViMo tool/utils.py — OCR + text-masking helpers (original was missing from the ViMo release).

Faithful to ViMo's check_fix.py masking convention:
  - each OCR text box -> white fill + black border (width=10), box expanded by ±5px
  - ocr_json rows are 1-indexed {id, text, Location:[x0,y0,x1,y1]}  (matches check_fix.detect_text_save idx+1
    and the remove_ids = [int(key) ...] / item['id'] filtering)
  - the *_id image additionally draws each box's numeric id so the VLM ("Screenshot with Mask") can
    reference masks by id.

OCR backend: easyocr (ViMo used PaddleOCR; the paddle 3.0.0 build in the `ocr` env is broken by a PIR
predictor bug, so we substitute easyocr — same job: detect text boxes >= min size. Backend-agnostic;
the STR is defined by the mask format above + check_fix's static-element unmask, not by which detector
found the boxes). min box size 30x30 as in generate_ocr.py.
"""
import json
import os
from PIL import Image, ImageDraw, ImageFont

_READER = None
_FONT_CACHE = {}
_FONT_PATH = "/NHNHOME/data/sanghyeok/ViMo/Arial.ttf"


def _reader():
    global _READER
    if _READER is None:
        import easyocr
        _READER = easyocr.Reader(['en'], gpu=True)
    return _READER


def _font(size):
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.truetype(_FONT_PATH, size)
        except Exception:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def _ocr_boxes(image_path, min_width, min_height):
    """Return [{id, text, Location:[x0,y0,x1,y1]}] (1-indexed) for OCR boxes >= min size."""
    dets = _reader().readtext(image_path)
    boxes = []
    for poly, txt, conf in dets:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        x0, y0, x1, y1 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        if (x1 - x0) < min_width or (y1 - y0) < min_height:
            continue
        boxes.append({"id": len(boxes) + 1, "text": txt, "Location": [x0, y0, x1, y1]})
    return boxes


def _mask_boxes(base_img, ocr_rows, draw_id=False):
    """Apply ViMo mask (white fill + black border width=10, ±5px) to a copy of base_img."""
    im = base_img.convert("RGBA")
    draw = ImageDraw.Draw(im, "RGBA")
    for item in ocr_rows:
        x_min, y_min, x_max, y_max = item["Location"]
        draw.rectangle(((x_min - 5, y_min - 5), (x_max + 5, y_max + 5)), fill=(255, 255, 255, 255))
        draw.rectangle(((x_min - 5, y_min - 5), (x_max + 5, y_max + 5)), outline=(0, 0, 0, 255), width=10)
        if draw_id:
            h = max(12, min(40, (y_max - y_min)))
            draw.text((x_min, y_min - 4), str(item["id"]), fill=(255, 0, 0, 255), font=_font(h))
    return im.convert("RGB")


def detect_text_save(image_path, output_path, min_width=30, min_height=30, output_path_id=None):
    """OCR image; save masked image to output_path (+ id-labeled to output_path_id).
    Returns the ocr_json list of 1-indexed {id, text, Location}."""
    boxes = _ocr_boxes(image_path, min_width, min_height)
    base = Image.open(image_path).convert("RGB")
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        _mask_boxes(base, boxes, draw_id=False).save(output_path)
    if output_path_id:
        os.makedirs(os.path.dirname(output_path_id) or ".", exist_ok=True)
        _mask_boxes(base, boxes, draw_id=True).save(output_path_id)
    return boxes


def remove_text_save(image_path, output_path, min_width=30, min_height=30):
    """Masked image only (no id labels)."""
    return detect_text_save(image_path, output_path, min_width, min_height, output_path_id=None)


def remove_text_save_withid(image_path, output_path, output_path_id, min_width=30, min_height=30):
    """Masked image + id-labeled image."""
    return detect_text_save(image_path, output_path, min_width, min_height, output_path_id=output_path_id)


def read_ocr(json_path):
    """Load an ocr json file (list of {id,text,Location})."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)
