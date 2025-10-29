import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _polygon_points_from_result(result_item: Dict, image_shape: Tuple[int, int]) -> np.ndarray:
    h, w = image_shape[:2]
    points = result_item.get("value", {}).get("points", [])
    # points: list of [x%, y%]
    abs_pts = [(int(p[0] * w / 100.0), int(p[1] * h / 100.0)) for p in points]
    return np.array(abs_pts, dtype=np.int32)


def _rect_points_from_result(result_item: Dict, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    h, w = image_shape[:2]
    v = result_item.get("value", {})
    x = int(v.get("x", 0) * w / 100.0)
    y = int(v.get("y", 0) * h / 100.0)
    rw = int(v.get("width", 0) * w / 100.0)
    rh = int(v.get("height", 0) * h / 100.0)
    return x, y, rw, rh


def build_mask_from_ls_results(results: List[Dict], image: np.ndarray, label_name: str = "Defect") -> np.ndarray:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for item in results:
        if item.get("type") in {"rectanglelabels", "polygonlabels"}:
            labels = item.get("value", {}).get("labels", [])
            if not labels or labels[0] != label_name:
                continue

            if item["type"] == "polygonlabels":
                pts = _polygon_points_from_result(item, image.shape)
                if pts.size:
                    cv2.fillPoly(mask, [pts], 255)
            else:
                x, y, rw, rh = _rect_points_from_result(item, image.shape)
                cv2.rectangle(mask, (x, y), (x + rw, y + rh), 255, thickness=-1)
    return mask


def overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    blue = np.zeros_like(image)
    blue[:, :] = (255, 100, 0)  # BGR for blue-ish
    alpha = (mask > 0).astype(np.float32)[:, :, None]
    overlay = (image * (1 - 0.4 * alpha) + blue * (0.4 * alpha)).astype(np.uint8)
    # draw contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    return overlay


def find_image_path(task: Dict, images_root: Path) -> Path:
    src = task.get("data", {}).get("image")
    if not src:
        return None
    p = Path(src)
    if p.exists():
        return p
    candidate = images_root / Path(src).name
    if candidate.exists():
        return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description="Конвертация экспорта Label Studio в маски и оверлеи")
    parser.add_argument("export_json", type=str, help="Путь к JSON экспорту Label Studio")
    parser.add_argument("images_root", type=str, help="Папка с исходными изображениями")
    parser.add_argument("output_dir", type=str, nargs="?", default="ls_results", help="Папка для сохранения результатов")
    parser.add_argument("--label", type=str, default="Defect", help="Имя метки в Label Studio")

    args = parser.parse_args()

    export_path = Path(args.export_json)
    if not export_path.exists():
        raise SystemExit(f"Файл экспорта не найден: {export_path}")

    images_root = Path(args.images_root)
    if not images_root.exists():
        raise SystemExit(f"Папка изображений не найдена: {images_root}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(export_path.read_text(encoding="utf-8"))
    # export can be list of tasks or dict with 'tasks'
    tasks = data if isinstance(data, list) else data.get("tasks", [])
    processed = 0

    for task in tasks:
        image_path = find_image_path(task, images_root)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        # pick first completed annotation
        ann_list = task.get("annotations", []) or task.get("completions", [])
        if not ann_list:
            continue
        ann = ann_list[0]
        results = ann.get("result", [])
        if not results:
            continue

        mask = build_mask_from_ls_results(results, image, label_name=args.label)
        overlay = overlay_mask(image, mask)

        stem = image_path.stem
        cv2.imwrite(str(out_dir / f"{stem}_mask.png"), mask)
        cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), overlay)
        processed += 1

    print(f"Обработано задач: {processed}")
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main()


