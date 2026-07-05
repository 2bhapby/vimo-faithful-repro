#!/usr/bin/env python3
"""ViMo generate_ocr.py equivalent — faithful STR step 1 (OCR + id-masked images).

For every AndroidControl screenshot, detect text boxes and emit:
  vimo_exact/paddleocr_json/<ep>.json          list-per-image of {id,text,Location}
  vimo_exact/paddleocr_image_id/<ep>/<img>     id-labeled masked image (VLM "Screenshot with Mask")

Uses tool.utils.detect_text_save (easyocr backend, ViMo mask format). Resumable: skips episodes whose
json already exists. Output to a NEW folder (never overwrites android_control/str_data).
"""
import json
import os
import sys

sys.path.insert(0, "/NHNHOME/data/sanghyeok/tool")
import utils  # noqa: E402
from tqdm import tqdm  # noqa: E402

ROOT = "/NHNHOME/data/sanghyeok/android_control"
IMAGE_ROOT = f"{ROOT}/images"
OUT = f"{ROOT}/vimo_exact"
OUT_JSON = f"{OUT}/paddleocr_json"
OUT_IMG_ID = f"{OUT}/paddleocr_image_id"
DIC = "/NHNHOME/data/sanghyeok/ViMo/data/control_dic.json"


def main():
    os.makedirs(OUT_JSON, exist_ok=True)
    os.makedirs(OUT_IMG_ID, exist_ok=True)
    ep_ids = sorted(json.load(open(DIC)).keys())
    print(f"[ocr] {len(ep_ids)} episodes", flush=True)
    done = 0
    for ep in tqdm(ep_ids):
        out_json = f"{OUT_JSON}/{ep}.json"
        if os.path.exists(out_json):
            done += 1
            continue
        ep_dir = f"{IMAGE_ROOT}/{ep}"
        if not os.path.isdir(ep_dir):
            continue
        out_id_dir = f"{OUT_IMG_ID}/{ep}"
        os.makedirs(out_id_dir, exist_ok=True)
        images = sorted(os.listdir(ep_dir))
        ocr_ep = []
        for img in images:
            ocr_json = utils.detect_text_save(
                f"{ep_dir}/{img}", None, min_width=30, min_height=30,
                output_path_id=f"{out_id_dir}/{img}")
            ocr_ep.append(ocr_json)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(ocr_ep, f, ensure_ascii=False)
        done += 1
        if done % 50 == 0:
            print(f"  [{done}/{len(ep_ids)}]", flush=True)
    print(f"=== OCR DONE: {done}/{len(ep_ids)} episodes -> {OUT} ===", flush=True)


if __name__ == "__main__":
    main()
