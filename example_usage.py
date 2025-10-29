"""
Пример использования класса PreformDefectDetector
"""

import cv2
import numpy as np
from preform_segmentation import PreformDefectDetector


def example_single_image():
    """Пример обработки одного изображения"""
    detector = PreformDefectDetector()
    
    # Укажите путь к вашему изображению
    image_path = "data/preform_example.jpg"
    
    try:
        result = detector.process_image(image_path, output_dir="results")
        
        print("Результаты обработки:")
        print(f"  Изображение: {result['image_path']}")
        print(f"  Найдено дефектов: {result['defect_count']}")
        print(f"  Метод: {result['method']}")
        print(f"  Результат сохранен: {result['output_path']}")
        print(f"  Маска сохранена: {result['mask_path']}")
        
    except FileNotFoundError:
        print(f"Файл {image_path} не найден. Убедитесь, что вы создали папку 'data' и поместили туда изображения.")
    except Exception as e:
        print(f"Ошибка при обработке: {e}")


def example_batch_processing():
    """Пример обработки нескольких изображений"""
    detector = PreformDefectDetector()
    
    # Список путей к изображениям
    image_paths = [
        "data/preform1.jpg",
        "data/preform2.jpg",
        "data/preform3.jpg"
    ]
    
    results = []
    for image_path in image_paths:
        try:
            result = detector.process_image(image_path, output_dir="results")
            results.append(result)
            print(f"Обработано: {image_path} - Найдено дефектов: {result['defect_count']}")
        except FileNotFoundError:
            print(f"Пропущено: {image_path} (файл не найден)")
        except Exception as e:
            print(f"Ошибка при обработке {image_path}: {e}")
    
    # Сводная статистика
    if results:
        total_defects = sum(r['defect_count'] for r in results)
        print(f"\nСводка:")
        print(f"  Всего обработано: {len(results)}")
        print(f"  Общее количество дефектов: {total_defects}")
        print(f"  Среднее количество дефектов на изображение: {total_defects/len(results):.2f}")


def example_custom_thresholds():
    """Пример с настройкой пороговых значений"""
    detector = PreformDefectDetector()
    
    # Настройка пороговых значений для синего цвета в HSV
    detector.blue_lower = np.array([100, 40, 40])  # Более темный синий
    detector.blue_upper = np.array([130, 255, 255])
    
    # Загрузка и обработка изображения
    image = cv2.imread("data/preform_example.jpg")
    if image is not None:
        results = detector.detect_defects_hsv(image)
        result_image = detector.draw_results(image, results)
        
        cv2.imshow("Результат", result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Пример использования системы детектирования дефектов преформ\n")
    
    # Пример 1: Обработка одного изображения
    print("=== Пример 1: Обработка одного изображения ===")
    example_single_image()
    
    print("\n" + "="*50 + "\n")
    
    # Пример 2: Обработка нескольких изображений
    print("=== Пример 2: Пакетная обработка ===")
    example_batch_processing()

