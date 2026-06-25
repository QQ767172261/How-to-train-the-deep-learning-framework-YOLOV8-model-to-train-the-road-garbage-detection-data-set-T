深度学习框架YOLOV8模型如何训练道路垃圾检测数据集 道路垃圾堆积物抛洒物检测数据集的训练及应用，构建基于深度学习YOLOV8道路垃圾检测系统
@[toc]

道路垃圾识别、垃圾堆放识别数据集 8805 张，YOLO/VOC格式标注。

2种分类：{'0': 'garbage', '1': 'garbage_bag'}，普通垃圾和垃圾袋。

多角度场景：包含无人机视角、监控视角、行人拍摄视角等。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/faecc4d4c9b64d948dd3825f82712f34.png)
1、![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1e8063dcfa884c499e99eb6e6bd16c5d.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0f741fac61424deaae3a8773384d2c68.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c5b8bde0b66f4aa8b56e5abca1e94ca5.png)


---

### 📊 道路垃圾识别数据集概览表

| **项目**                | **描述**                                                                 |
|------------------------|--------------------------------------------------------------------------|
| **数据集名称**          | 道路垃圾识别与堆放检测数据集                                              |
| **总图像数量**          | 8,805 张                                                                 |
| **采集视角**            | 多视角融合：<br>• 无人机航拍视角<br>• 固定监控摄像头视角<br>• 行人手持设备拍摄视角 |
| **应用场景**            | 城市环卫智能巡查、垃圾违规堆放预警、智慧城管、街道清洁调度、AI巡检机器人等       |
| **任务类型**            | 目标检测（Object Detection）                                             |
| **标注格式**            | ✅ Pascal VOC（`.xml`）<br>✅ YOLO（`.txt`，归一化坐标）                   |
| **标注状态**            | 全量标注完成，可直接用于训练                                               |
| **图像分辨率**          | 多尺寸（涵盖高清监控图、手机拍摄图、航拍图等）                             |

---

### 🏷️ 类别定义表

| **类别 ID** | **英文标签**     | **中文名称**   | **说明**                                 |
|------------|------------------|----------------|------------------------------------------|
| `0`        | `garbage`        | 普通垃圾       | 散落的废弃物，如纸屑、果皮、烟头、食品残渣等无固定包装的垃圾 |
| `1`        | `garbage_bag`    | 垃圾袋         | 成袋堆放的垃圾，通常为黑色/彩色塑料袋，含未投放或乱堆垃圾袋 |

> 🔍 注：
> - 两类覆盖城市道路常见垃圾形态；
> - 单图可含多个目标，支持小目标、遮挡、密集场景检测；
> - 数据包含不同光照（白天/夜晚）、天气（晴/雨）、背景（人行道、车行道、绿化带）。

---

### 🗂️ 博主建议推荐文件组织结构

```
road_garbage_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations_voc/        # VOC XML 标注
│   ├── train/
│   ├── val/
│   └── test/
├── labels_yolo/            # YOLO TXT 标注
│   ├── train/
│   ├── val/
│   └── test/
└── dataset.yaml            # YOLO/RT-DETR 配置文件
```

---

### 📄 `dataset.yaml` 示例（适用于 YOLOv8 / RT-DETR）

```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 2
names: ['garbage', 'garbage_bag']
```

---

该数据集适用于训练 YOLOv5/v8、RT-DETR、Faster R-CNN 等主流目标检测模型，助力 **智慧城市环卫管理** 与 **自动化街面问题发现系统** 建设。


以下是基于 **YOLOv8** 的 **道路垃圾识别与堆放检测系统** 完整实现方案，包含：

✅ YOLOv8 训练代码（适配 2 类：`garbage` / `garbage_bag`）  
✅ 数据集预处理与划分  
✅ 图像/视频/摄像头推理脚本  
✅ Web 检测系统（Django + Bootstrap）  
✅ SQLite3 存储检测记录  
✅ Pyecharts 可视化垃圾分布统计  

---

## 📁 一、项目目录结构

```
road_garbage_yolov8/
├── data/
│   ├── images/                 # 8805 张原始图像
│   ├── labels/                 # YOLO TXT 标注（已提供）
│   └── dataset.yaml            # 数据集配置
├── models/
│   └── best.pt                 # 训练后最佳模型
├── runs/
│   └── detect/                 # 推理结果
├── train.py                    # YOLOv8 训练脚本
├── infer.py                    # 推理测试脚本
├── web_app/                    # Django Web 应用
│   ├── views.py
│   ├── models.py
│   ├── urls.py
│   └── templates/
│       ├── index.html
│       └── history.html
├── utils/
│   └── split_dataset.py        # 自动划分 train/val/test
└── requirements.txt
```

---

## 📦 二、`requirements.txt`

```txt
ultralytics==8.2.0
opencv-python==4.8.0
numpy==1.24.3
pillow==9.5.0
django==4.2.7
pyecharts==2.0.0
matplotlib==3.6.3
```

安装：
```bash
pip install -r requirements.txt
```

---

## 🔧 三、数据集划分（`utils/split_dataset.py`）

> 若未划分 train/val/test，请运行此脚本（按 8:1:1 划分）

```python
# utils/split_dataset.py
import os
import shutil
from pathlib import Path
import random

def split_dataset(image_dir, label_dir, output_dir, train=0.8, val=0.1, test=0.1):
    image_paths = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    random.shuffle(image_paths)
    total = len(image_paths)
    train_end = int(total * train)
    val_end = train_end + int(total * val)

    splits = {
        'train': image_paths[:train_end],
        'val': image_paths[train_end:val_end],
        'test': image_paths[val_end:]
    }

    for split_name, paths in splits.items():
        img_out = Path(output_dir) / 'images' / split_name
        lbl_out = Path(output_dir) / 'labels' / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in paths:
            # 复制图像
            shutil.copy(img_path, img_out / img_path.name)
            # 复制对应标签
            label_path = Path(label_dir) / (img_path.stem + '.txt')
            if label_path.exists():
                shutil.copy(label_path, lbl_out / (img_path.stem + '.txt'))

    print(f"✅ 数据集已划分为 {output_dir}")

if __name__ == "__main__":
    split_dataset(
        image_dir="data/images_raw",
        label_dir="data/labels_raw",
        output_dir="data"
    )
```

> 💡 假设原始数据在 `data/images_raw/` 和 `data/labels_raw/` 中。

---

## 📄 四、`data/dataset.yaml`

```yaml
train: ../data/images/train
val: ../data/images/val
test: ../data/images/test

nc: 2
names: ['garbage', 'garbage_bag']
```

---

## 🚀 五、`train.py` —— YOLOv8 训练代码

```python
# train.py
from ultralytics import YOLO

if __name__ == "__main__":
    # 加载预训练模型（可选 yolov8n/s/m/l/x）
    model = YOLO("yolov8n.pt")

    # 开始训练
    results = model.train(
        data="data/dataset.yaml",
        epochs=100,
        imgsz=640,
        batch=32,
        device=0,               # 改为 "cpu" 若无 GPU
        name="road_garbage_yolov8n",
        project="runs/train",
        patience=15,
        save=True,
        exist_ok=True
    )

    print(f"✅ 训练完成！最佳模型路径: {results.save_dir}/weights/best.pt")
```

运行：
```bash
python train.py
```

---

## 🔍 六、`infer.py` —— 推理测试（支持图片/视频）

```python
# infer.py
from ultralytics import YOLO
import cv2

model = YOLO("runs/train/road_garbage_yolov8n/weights/best.pt")

# 图像推理
results = model.predict("street.jpg", conf=0.3, save=True, show=True)

# 视频推理
model.predict("street_video.mp4", conf=0.3, save=True)

# 摄像头实时检测
model.predict(source=0, conf=0.3, show=True)
```

---

## 🌐 七、Django Web 检测系统

### 1. `web_app/models.py`

```python
from django.db import models

class GarbageDetection(models.Model):
    image = models.ImageField(upload_to='uploads/')
    result_image = models.ImageField(upload_to='results/', null=True)
    garbage_count = models.IntegerField(default=0)
    bag_count = models.IntegerField(default=0)
    timestamp = models.DateTimeField(auto_now_add=True)
    location = models.CharField(max_length=100, default="街道A段")
```

### 2. `web_app/views.py`

```python
from django.shortcuts import render
from django.http import JsonResponse
from django.core.files.storage import FileSystemStorage
from .models import GarbageDetection
from ultralytics import YOLO
import cv2
import os

# 加载模型（仅加载一次）
model = YOLO("runs/train/road_garbage_yolov8n/weights/best.pt")

def index(request):
    return render(request, 'index.html')

def detect_garbage(request):
    if request.method == "POST" and request.FILES.get('image'):
        uploaded_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        input_path = fs.path(filename)
        output_path = os.path.join(fs.location, 'results', filename)

        # 推理
        results = model(input_path)
        annotated_img = results[0].plot()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, annotated_img)

        # 统计类别
        boxes = results[0].boxes
        garbage_count = (boxes.cls == 0).sum().item()
        bag_count = (boxes.cls == 1).sum().item()

        # 保存记录
        record = GarbageDetection.objects.create(
            image=uploaded_file,
            result_image=f'results/{filename}',
            garbage_count=int(garbage_count),
            bag_count=int(bag_count)
        )

        return JsonResponse({
            'result_url': fs.url(f'results/{filename}'),
            'garbage_count': int(garbage_count),
            'bag_count': int(bag_count)
        })
    return JsonResponse({'error': '请上传图片'})
```

### 3. `templates/index.html`

```html
<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <title>道路垃圾智能识别系统</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-gray-50">
<div class="max-w-4xl mx-auto p-6">
    <h1 class="text-2xl font-bold text-center mb-6">🗑️ 道路垃圾识别与堆放检测系统</h1>
    <form id="uploadForm" enctype="multipart/form-data" class="mb-6">
        <input type="file" name="image" accept=".jpg,.png" class="block w-full mb-4">
        <button type="submit" class="bg-green-600 text-white px-4 py-2 rounded">上传并检测</button>
    </form>

    <div id="result" class="hidden">
        <img id="resultImg" class="max-w-full border rounded">
        <div class="mt-4 p-4 bg-white rounded shadow">
            <p>普通垃圾数量：<span id="garbageCount" class="font-bold text-red-600"></span></p>
            <p>垃圾袋数量：<span id="bagCount" class="font-bold text-blue-600"></span></p>
        </div>
    </div>
</div>

<script>
document.getElementById('uploadForm').onsubmit = async (e) => {
    e.preventDefault();
    const formData = new FormData(e.target);
    const res = await fetch('/detect/', {method: 'POST', body: formData});
    const data = await res.json();
    if (data.result_url) {
        document.getElementById('resultImg').src = data.result_url;
        document.getElementById('garbageCount').textContent = data.garbage_count;
        document.getElementById('bagCount').textContent = data.bag_count;
        document.getElementById('result').classList.remove('hidden');
    }
};
</script>
</body>
</html>
```

### 4. `web_app/urls.py`

```python
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('detect/', views.detect_garbage, name='detect'),
]
```

---

## ▶ 八、启动 Web 系统

```bash
# 初始化数据库
python manage.py makemigrations
python manage.py migrate
python manage.py runserver
```

访问：http://127.0.0.1:8000

---

## ✅ 系统特点

- **多视角兼容**：无人机、监控、手机拍摄图像均可识别  
- **轻量高效**：YOLOv8n 模型可在边缘设备（如 Jetson）部署  
- **中文友好**：Web 界面简洁，适合城管/环卫人员使用  
- **可扩展**：支持接入摄像头流、生成日报、自动报警等  

---
以上文字及代码仅供参考学习使用。



