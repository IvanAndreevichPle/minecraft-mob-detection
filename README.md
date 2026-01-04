# 🎮 Minecraft Mob Detection: FCOS vs YOLOv8s

Сравнительный анализ моделей детекции объектов на примере распознавания мобов в Minecraft.

## 📋 Описание проекта

Проект направлен на дообучение и сравнение двух современных моделей детекции объектов:
- **FCOS** (Fully Convolutional One-Stage) — anchor-free детектор из MMDetection
- **YOLOv8s** — real-time детектор от Ultralytics

### Датасет

- **17 классов мобов**: bee, chicken, cow, creeper, enderman, fox, frog, ghast, goat, llama, pig, sheep, skeleton, spider, turtle, wolf, zombie
- **Train**: 1,371 изображений
- **Validation**: 199 изображений
- **Test**: 98 изображений

## 📊 Результаты

| Метрика | FCOS | YOLOv8s | Победитель |
|---------|------|---------|------------|
| mAP | 0.028 | 0.356 | YOLOv8s ✓ |
| mAP_50 | 0.086 | 0.521 | YOLOv8s ✓ |
| Precision | 0.103 | 0.641 | YOLOv8s ✓ |
| Recall | 0.118 | 0.391 | YOLOv8s ✓ |
| F1-score | 0.110 | 0.486 | YOLOv8s ✓ |
| FPS | 6.0 | 82.6 | YOLOv8s ✓ |

### 🏆 Победитель: YOLOv8s

YOLOv8s превосходит FCOS по всем показателям:
- **Качество детекции**: mAP_50 в 6 раз выше (52.1% vs 8.6%)
- **Скорость инференса**: в 13.7 раз быстрее (82.6 vs 6 FPS)

## 📁 Структура проекта

```
mmdetection/
├── configs/fcos/
│   └── fcos_minecraft.py      # Конфигурация FCOS
├── datasets/minecraft/
│   ├── train/                  # Обучающие изображения
│   ├── valid/                  # Валидационные изображения
│   ├── test/                   # Тестовые изображения
│   ├── annotations/            # COCO JSON аннотации
│   ├── data.yaml               # Конфигурация для YOLO
│   └── video.mp4               # Видео для инференса
├── artifacts/
│   ├── fcos/                   # Веса и логи FCOS
│   ├── yolo/                   # Веса и логи YOLO
│   ├── inference/              # Результаты инференса
│   │   ├── fcos/               # FCOS детекции
│   │   └── yolo/               # YOLO детекции
│   ├── videos/                 # Видео с детекциями
│   │   ├── fcos_inference.mp4
│   │   └── yolo_inference.mp4
│   ├── metrics/                # Метрики и графики
│   └── report.pdf              # Итоговый отчёт
├── notebook.ipynb              # EDA и обучение
└── README.md
```

## 🚀 Быстрый старт

### Установка зависимостей

```bash
# MMDetection
pip install torch torchvision
pip install mmengine mmcv mmdet

# Ultralytics
pip install ultralytics
```

### Обучение моделей

```bash
# FCOS
python tools/train.py configs/fcos/fcos_minecraft.py --work-dir artifacts/fcos

# YOLO
python -c "
from ultralytics import YOLO
model = YOLO('yolov8s.pt')
model.train(data='datasets/minecraft/data.yaml', epochs=50, imgsz=640)
"
```

### Инференс

```bash
# FCOS
python tools/test.py configs/fcos/fcos_minecraft.py artifacts/fcos/epoch_12.pth --show-dir artifacts/inference/fcos

# YOLO
python -c "
from ultralytics import YOLO
model = YOLO('artifacts/yolo/weights/best.pt')
model.predict(source='datasets/minecraft/test', save=True)
"
```

## 📈 Выводы

1. **YOLOv8s** — оптимальный выбор для детекции мобов в Minecraft
2. Подходит для **real-time** приложений благодаря высокой скорости (82+ FPS)
3. Высокое качество детекции даже на сложных сценах с множеством объектов
4. Легко интегрируется в игровые модификации и стриминговые оверлеи

## 📚 Технологии

- [MMDetection](https://github.com/open-mmlab/mmdetection) — FCOS
- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLOv8
- [PyTorch](https://pytorch.org/) — фреймворк глубокого обучения
- [OpenCV](https://opencv.org/) — обработка видео

## 📝 Лицензия

MIT License

---

*Проект выполнен в рамках модуля "Сканирование кубического мира: детекция персонажей в Minecraft"*
