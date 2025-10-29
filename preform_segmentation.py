"""
Сегментация преформ и выявление брака по цвету
Синие преформы = брак, светлые = норма
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import json


def imread_unicode(path: str) -> np.ndarray:
    """Безопасное чтение изображений с путями на кириллице (Windows).
    Читает байты через np.fromfile и декодирует через cv2.imdecode.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


class PreformDefectDetector:
    """Класс для детектирования дефектных преформ по цвету"""
    
    def __init__(self):
        # Определение пороговых значений для синего цвета (брак)
        self.blue_lower = np.array([100, 50, 50])  # Нижняя граница синего в HSV
        self.blue_upper = np.array([130, 255, 255])  # Верхняя граница синего в HSV
        
        # Для альтернативного метода в RGB
        self.blue_rgb_lower = np.array([0, 0, 100])  # Нижняя граница синего в RGB
        self.blue_rgb_upper = np.array([100, 100, 255])  # Верхняя граница синего в RGB
    
    def detect_defects_hsv(self, image: np.ndarray) -> Dict:
        """
        Детектирование брака методом пороговой обработки в HSV
        Args:
            image: Входное изображение
        Returns:
            Словарь с результатами детектирования
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Создаем маску для синих преформ
        blue_mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        
        # Находим контуры синих областей
        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Фильтруем контуры по размеру
        min_area = 500  # Минимальная площадь контура
        defective_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        return {
            'mask': blue_mask,
            'contours': defective_contours,
            'defect_count': len(defective_contours)
        }
    
    def detect_defects_rgb(self, image: np.ndarray) -> Dict:
        """
        Детектирование брака методом пороговой обработки в RGB
        Args:
            image: Входное изображение
        Returns:
            Словарь с результатами детектирования
        """
        # Создаем маску для синих преформ в RGB
        blue_mask = cv2.inRange(image, self.blue_rgb_lower, self.blue_rgb_upper)
        
        # Находим контуры синих областей
        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Фильтруем контуры по размеру
        min_area = 500  # Минимальная площадь контура
        defective_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        return {
            'mask': blue_mask,
            'contours': defective_contours,
            'defect_count': len(defective_contours)
        }
    
    def draw_results(self, image: np.ndarray, results: Dict, method: str = 'both') -> np.ndarray:
        """
        Отрисовка результатов на изображении
        Args:
            image: Оригинальное изображение
            results: Результаты детектирования
            method: Метод визуализации ('both' - оба, 'contour' - только контуры)
        Returns:
            Изображение с отрисованными результатами
        """
        result_image = image.copy()
        
        # Рисуем контуры бракованных преформ
        for contour in results['contours']:
            # Получаем прямоугольник для контура
            x, y, w, h = cv2.boundingRect(contour)
            
            # Рисуем прямоугольник вокруг бракованной преформы
            cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
            
            # Добавляем метку
            label = "BRAK"
            cv2.putText(result_image, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Опционально рисуем сам контур
            if method == 'both':
                cv2.drawContours(result_image, [contour], -1, (0, 255, 0), 1)
        
        # Добавляем счетчик в верхний левый угол
        text = f"Defects found: {results['defect_count']}"
        cv2.putText(result_image, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return result_image
    
    def process_image(self, image_path: str, output_dir: str = "results") -> Dict:
        """
        Обработка одного изображения
        Args:
            image_path: Путь к изображению
            output_dir: Директория для сохранения результатов
        Returns:
            Словарь с результатами обработки
        """
        # Создаем директорию для результатов
        Path(output_dir).mkdir(exist_ok=True)
        
        # Загружаем изображение (Unicode-safe)
        image = imread_unicode(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        # Пробуем оба метода детектирования
        results_hsv = self.detect_defects_hsv(image)
        results_rgb = self.detect_defects_rgb(image)
        
        # Выбираем метод с большим количеством найденных дефектов
        if results_hsv['defect_count'] >= results_rgb['defect_count']:
            results = results_hsv
            method_name = 'HSV'
        else:
            results = results_rgb
            method_name = 'RGB'
        
        # Рисуем результаты
        result_image = self.draw_results(image, results)
        
        # Сохраняем результат
        image_name = Path(image_path).stem
        output_path = Path(output_dir) / f"{image_name}_result.jpg"
        cv2.imwrite(str(output_path), result_image)
        
        # Сохраняем маску
        mask_path = Path(output_dir) / f"{image_name}_mask.jpg"
        cv2.imwrite(str(mask_path), results['mask'])
        
        return {
            'image_path': image_path,
            'output_path': str(output_path),
            'mask_path': str(mask_path),
            'defect_count': results['defect_count'],
            'method': method_name
        }


def main():
    """Основная функция для обработки изображений"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Сегментация преформ и выявление брака')
    parser.add_argument('--input', '-i', type=str, help='Путь к изображению или директории с изображениями')
    parser.add_argument('--output', '-o', type=str, default='results', help='Директория для сохранения результатов')
    
    args = parser.parse_args()
    
    if not args.input:
        print("Ошибка: необходимо указать путь к изображению или директории")
        print("Использование: python preform_segmentation.py -i path/to/image.jpg")
        return
    
    detector = PreformDefectDetector()
    
    input_path = Path(args.input)
    results = []
    
    if input_path.is_file():
        # Обработка одного файла
        print(f"Обработка изображения: {input_path}")
        result = detector.process_image(str(input_path), args.output)
        results.append(result)
        print(f"Найдено дефектов: {result['defect_count']}")
    elif input_path.is_dir():
        # Обработка всех изображений в директории
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in input_path.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        print(f"Найдено изображений: {len(image_files)}")
        
        for image_file in image_files:
            print(f"Обработка: {image_file.name}")
            result = detector.process_image(str(image_file), args.output)
            results.append(result)
            print(f"  Найдено дефектов: {result['defect_count']}")
    else:
        print(f"Ошибка: путь {args.input} не существует")
        return
    
    # Сохраняем сводный отчет
    report_path = Path(args.output) / "report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nОбработка завершена. Результаты сохранены в: {args.output}")
    print(f"Всего обработано изображений: {len(results)}")
    print(f"Общее количество найденных дефектов: {sum(r['defect_count'] for r in results)}")


if __name__ == "__main__":
    main()


