import argparse
from pathlib import Path
import json


def collect_images(images_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for p in images_dir.rglob("*"):
        if p.suffix.lower() in exts:
            yield p


def main():
    parser = argparse.ArgumentParser(description="Подготовка tasks.json для импорта в Label Studio")
    parser.add_argument("images_dir", type=str, help="Папка с изображениями")
    parser.add_argument("output", type=str, nargs="?", default="tasks.json", help="Путь для сохранения tasks.json")

    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    if not images_dir.exists() or not images_dir.is_dir():
        raise SystemExit(f"Папка {images_dir} не найдена")

    tasks = [{"data": {"image": str(p.resolve())}} for p in collect_images(images_dir)]

    if not tasks:
        raise SystemExit("Изображения не найдены")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print(f"Создано заданий: {len(tasks)}")
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()


