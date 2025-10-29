"""
Скрипт для визуализации результатов детектирования
"""

import cv2
import numpy as np
from pathlib import Path
from preform_segmentation import PreformDefectDetector


def visualize_segmentation(image_path: str, save_path: str = None):
    """
    Визуализация процесса сегментации
    Args:
        image_path: Путь к изображению
        save_path: Путь для сохранения визуализации
    """
    detector = PreformDefectDetector()
    
    # Загружаем изображение
    image = cv2.imread(image_path)
    if image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return
    
    # Детектируем дефекты
    results_hsv = detector.detect_defects_hsv(image)
    results_rgb = detector.detect_defects_rgb(image)
    
    # Создаем визуализацию (4 панели)
    h, w = image.shape[:2]
    vis_height = h * 2
    vis_width = w * 2
    
    visualization = np.zeros((vis_height, vis_width, 3), dtype=np.uint8)
    
    # Панель 1: Оригинальное изображение
    visualization[0:h, 0:w] = image
    cv2.putText(visualization, "Original", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Панель 2: HSV маска
    mask_hsv_colored = cv2.cvtColor(results_hsv['mask'], cv2.COLOR_GRAY2BGR)
    visualization[0:h, w:vis_width] = mask_hsv_colored
    cv2.putText(visualization, f"HSV Mask (Defects: {results_hsv['defect_count']})", 
               (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Панель 3: RGB маска
    mask_rgb_colored = cv2.cvtColor(results_rgb['mask'], cv2.COLOR_GRAY2BGR)
    visualization[h:vis_height, 0:w] = mask_rgb_colored
    cv2.putText(visualization, f"RGB Mask (Defects: {results_rgb['defect_count']})", 
               (10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Панель 4: Результат с контурами
    result_image = detector.draw_results(image, results_hsv)
    visualization[h:vis_height, w:vis_width] = result_image
    cv2.putText(visualization, "Detection Result", 
               (w + 10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Сохраняем или показываем
    if save_path:
        cv2.imwrite(save_path, visualization)
        print(f"Визуализация сохранена: {save_path}")
    else:
        # Показываем в окне
        cv2.imshow("Segmentation Visualization", visualization)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def compare_methods(image_path: str):
    """
    Сравнение эффективности методов детектирования
    Args:
        image_path: Путь к изображению
    """
    detector = PreformDefectDetector()
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"Не удалось загрузить изображение: {image_path}")
        return
    
    # Пробуем оба метода
    results_hsv = detector.detect_defects_hsv(image)
    results_rgb = detector.detect_defects_rgb(image)
    
    # Создаем результат с HSV
    result_hsv = detector.draw_results(image.copy(), results_hsv)
    
    # Создаем результат с RGB
    result_rgb = detector.draw_results(image.copy(), results_rgb)
    
    # Объединяем результаты
    h, w = image.shape[:2]
    comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
    
    comparison[0:h, 0:w] = result_hsv
    comparison[0:h, w:w*2] = result_rgb
    
    # Добавляем подписи
    cv2.putText(comparison, "HSV Method", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(comparison, "RGB Method", (w + 10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Показываем
    cv2.imshow("Method Comparison", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Визуализация результатов сегментации')
    parser.add_argument('--input', '-i', type=str, required=True, 
                       help='Путь к изображению')
    parser.add_argument('--save', '-s', type=str, 
                       help='Путь для сохранения визуализации')
    parser.add_argument('--compare', '-c', action='store_true',
                       help='Сравнить методы детектирования')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_methods(args.input)
    else:
        visualize_segmentation(args.input, args.save)

