"""
Flask веб-приложение для обработки преформ через браузер
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
from pathlib import Path
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from preform_segmentation import PreformDefectDetector
import base64
import json
from datetime import datetime

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Макс. размер файла 16MB
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'static/results'

# Создаем необходимые директории
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)
Path(app.config['RESULTS_FOLDER']).mkdir(exist_ok=True)

# Инициализируем детектор
detector = PreformDefectDetector()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'gif'}


def allowed_file(filename):
    """Проверка допустимого расширения файла"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def encode_image_to_base64(image_path):
    """Кодирование изображения в base64"""
    with open(image_path, 'rb') as image_file:
        encoded = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded


@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Обработка загрузки и обработки изображения"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'Файл не найден'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'Файл не выбран'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Недопустимый формат файла'}), 400
        
        # Сохраняем файл
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Обрабатываем изображение
        result = detector.process_image(filepath, output_dir=app.config['RESULTS_FOLDER'])
        
        # Кодируем результаты в base64
        original_base64 = encode_image_to_base64(filepath)
        result_base64 = encode_image_to_base64(result['output_path'])
        mask_base64 = encode_image_to_base64(result['mask_path'])
        
        # Возвращаем результаты
        return jsonify({
            'success': True,
            'defect_count': result['defect_count'],
            'method': result['method'],
            'original_image': original_base64,
            'result_image': result_base64,
            'mask_image': mask_base64,
            'filename': filename
        })
    
    except Exception as e:
        print(f"Ошибка при обработке: {str(e)}")
        return jsonify({'error': f'Ошибка обработки: {str(e)}'}), 500


@app.route('/results/<filename>')
def uploaded_file(filename):
    """Отдача загруженных файлов"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/info', methods=['GET'])
def get_info():
    """Получение информации о системе"""
    return jsonify({
        'name': 'Сегментация преформ',
        'version': '1.0',
        'description': 'Система выявления брака преформ по цвету',
        'allowed_formats': list(ALLOWED_EXTENSIONS),
        'defect_color': 'Синий',
        'normal_color': 'Светлый/Прозрачный'
    })


if __name__ == '__main__':
    print("Запуск веб-приложения для сегментации преформ...")
    print("Откройте браузер и перейдите по адресу: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

