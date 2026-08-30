# Static review các notebook Object Detection trên Kaggle

Ngày review: 2026-08-26

> Các kết luận ở phần 1–12 là lịch sử trước khi sửa. Phần 13–14 ghi lại các
> đợt tái kiểm tra trước đây. Trạng thái hiện hành và hướng dẫn chạy 50 epochs
> nằm tại **phần 18**. Các mô tả cũ về source `xyxy` và RT-DETR letterbox ở phần
> lịch sử không còn là contract hiện hành.

> **Kết luận hiện hành:** sáu notebook training đã đạt kiểm tra tĩnh để chạy
> một lượt baseline tối đa 50 epochs. Người chạy chỉ cần điền các path `None`
> trong cell cấu hình và attach đúng pretrained artifact trước khi bấm Run All.

## Phạm vi

Các notebook được kiểm tra:

1. `notebooks/kaggle_split_dataset.ipynb`
2. `notebooks/kaggle_yolo_vehicle_and_plate.ipynb`
3. `notebooks/kaggle_yolo_plate_only.ipynb`
4. `notebooks/kaggle_cnn_vehicle_and_plate.ipynb`
5. `notebooks/kaggle_cnn_plate_only.ipynb`
6. `notebooks/kaggle_transformer_vehicle_and_plate.ipynb`
7. `notebooks/kaggle_transformer_plate_only.ipynb`

Hình thức kiểm tra: review tĩnh, không chạy training và không sử dụng dataset/checkpoint thật.

## Kết luận tổng quát

Chưa nên chạy 6 notebook training trên Kaggle.

`kaggle_split_dataset.ipynb` hợp lệ về cú pháp, nhưng cả 6 notebook training đều hỏng ở bước tạo label:

- 5 notebook có `SyntaxError`.
- Notebook `kaggle_transformer_plate_only.ipynb` không lỗi cú pháp nhưng ghi sai định dạng label khi một ảnh có nhiều bbox.

Mapping nhãn và cách cấu hình head của ba model nhìn chung đúng. Pretrained được thiết kế để upload lên Kaggle rồi truyền vào bằng đường dẫn local. Phép letterbox không làm biến dạng tỷ lệ ảnh và bbox được biến đổi tương ứng, nhưng còn sai số làm tròn nhỏ và chưa có bước chuyển prediction của CNN/RT-DETR trở lại hệ tọa độ ảnh gốc.

## 1. Lỗi chặn chạy

### 1.1. Năm notebook có lỗi cú pháp

Các notebook sau có lỗi tại cell 5:

- `kaggle_cnn_plate_only.ipynb`
- `kaggle_cnn_vehicle_and_plate.ipynb`
- `kaggle_transformer_vehicle_and_plate.ipynb`
- `kaggle_yolo_plate_only.ipynb`
- `kaggle_yolo_vehicle_and_plate.ipynb`

Lỗi được phát hiện bằng cách compile tĩnh từng code cell:

```text
SyntaxError: unterminated string literal (detected at line 85)
```

Nguyên nhân là biểu thức `\n`.join bị lưu sai thành các dòng chứa string chưa đóng:

```python
(output_labels / f'{stem}.txt').write_text(
    '
'.join(records) + ('
' if records else ''), encoding='utf-8'
)
```

Đoạn đúng cần là:

```python
(output_labels / f'{stem}.txt').write_text(
    '\n'.join(records) + ('\n' if records else ''),
    encoding='utf-8',
)
```

### 1.2. Transformer plate-only nối sai các bbox

`kaggle_transformer_plate_only.ipynb` hiện dùng:

```python
(output_labels / f'{stem}.txt').write_text(
    ''.join(records) + ('' if records else ''),
    encoding='utf-8',
)
```

Nếu ảnh có nhiều bbox, các record sẽ bị nối liền thành một dòng không hợp lệ. Notebook này cũng phải dùng:

```python
(output_labels / f'{stem}.txt').write_text(
    '\n'.join(records) + ('\n' if records else ''),
    encoding='utf-8',
)
```

## 2. Hợp đồng dữ liệu và mapping nhãn

### 2.1. Dữ liệu nguồn

Notebook hiểu mỗi annotation nguồn có dạng:

```text
class_id xmin ymin xmax ymax
```

Các tọa độ được chuẩn hóa trong đoạn `[0, 1]`.

Định dạng này không phải định dạng YOLO native `xc yc width height`. Notebook staging chủ động chuyển đổi trước khi truyền dữ liệu cho YOLO hoặc các dataset adapter khác.

### 2.2. Bài toán 6 nhãn

Mapping hiện tại:

```text
0 motorcycle
1 car
2 truck
3 bus
4 van
5 license_plate_2line
```

Notebook giữ nguyên các ID `0..5`. Cấu hình này đúng nếu annotation nguồn tuân thủ mapping trên.

### 2.3. Bài toán plate-only

Notebook chỉ giữ source class `5` và remap thành class `0`:

```python
'source_classes': {5},
'class_remap': {5: 0},
```

Cấu hình này đúng với yêu cầu chỉ phát hiện `license_plate_2line`.

### 2.4. Mapping theo backend

- YOLO dùng class ID zero-based: đúng.
- RT-DETR dùng class ID zero-based và `num_labels` bằng 6 hoặc 1: đúng.
- Faster R-CNN dành class `0` cho background. Notebook cộng `1` vào target label và tạo predictor có `len(class_names) + 1` output: đúng.

## 3. Cách nhập pretrained hiện tại

Pretrained không được tự tải theo model name. Người dùng phải upload checkpoint/model snapshot lên Kaggle dưới dạng Kaggle Dataset rồi điền `pretrained_path` trong cell 1.

Các placeholder đường dẫn được resolve ngay trong cell 1. Vì vậy phải sửa tất cả giá trị `None` trước khi chạy toàn bộ notebook.

### 3.1. YOLO

Notebook yêu cầu đường dẫn trực tiếp tới file `.pt`, ví dụ:

```python
TRAINING_CONFIG['yolo']['pretrained_path'] = (
    '/kaggle/input/object-detection-weights/yolo26n.pt'
)
```

Sau đó model được tạo bằng:

```python
UltralyticsYOLO(str(source))
```

Cách này phù hợp với API Ultralytics. Tài liệu chính thức cũng sử dụng:

```python
model = YOLO('yolo26n.pt')
```

Tham khảo: <https://docs.ultralytics.com/modes/train>

Rủi ro hiện tại:

- Notebook không xác minh checkpoint thực sự là YOLO26n.
- Một checkpoint YOLO khác có thể được nạp và notebook sẽ train kiến trúc chứa trong checkpoint đó.
- Việc hỗ trợ YOLO26 phụ thuộc phiên bản Ultralytics.

### 3.2. Faster R-CNN

Notebook yêu cầu một file `.pth`, ví dụ state dict COCO chính thức:

```python
TRAINING_CONFIG['cnn']['pretrained_path'] = (
    '/kaggle/input/object-detection-weights/'
    'fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
)
```

Luồng khởi tạo hiện tại:

1. Tạo `fasterrcnn_resnet50_fpn_v2` với `weights=None`.
2. Nạp toàn bộ state dict từ `pretrained_path`.
3. Thay classification head COCO bằng head có 7 output cho bài toán 6 nhãn hoặc 2 output cho plate-only.

Luồng trên đúng nếu checkpoint là state dict COCO của đúng kiến trúc `fasterrcnn_resnet50_fpn_v2`.

Theo TorchVision, pretrained weights mặc định của model này là `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`:

<https://docs.pytorch.org/vision/0.28/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html>

Không nên đưa checkpoint đã fine-tune 6/1 nhãn vào `pretrained_path`, vì code nạp checkpoint trước khi thay COCO head. Head trong checkpoint fine-tuned có thể không khớp head COCO tại thời điểm `load_state_dict`.

Resume training đã có đường riêng qua `last.pt` trong thư mục artifact.

### 3.3. RT-DETRv2

`pretrained_path` phải trỏ tới một thư mục model snapshot hoàn chỉnh, không phải chỉ một file `.safetensors`:

```python
TRAINING_CONFIG['transformer']['pretrained_path'] = (
    '/kaggle/input/rtdetr-v2-r50vd/rtdetr_v2_r50vd'
)
```

Thư mục tối thiểu cần có:

```text
config.json
preprocessor_config.json
model.safetensors
```

Model phù hợp với cấu hình dự án là:

```text
PekingU/rtdetr_v2_r50vd
```

Tham khảo model snapshot chính thức:

<https://huggingface.co/PekingU/rtdetr_v2_r50vd>

Notebook dùng:

```python
AutoImageProcessor.from_pretrained(
    model_path,
    local_files_only=True,
)

AutoModelForObjectDetection.from_pretrained(
    model_path,
    local_files_only=True,
    ignore_mismatched_sizes=True,
    **label_config,
)
```

`ignore_mismatched_sizes=True` là hợp lý để thay classification head từ 80 lớp COCO sang 6 hoặc 1 lớp trong khi giữ pretrained weights của các phần còn lại.

RT-DETR image processor nhận annotation kiểu COCO `xywh`, đúng với adapter trong notebook:

<https://huggingface.co/docs/transformers/tasks/object_detection>

Rủi ro hiện tại: notebook chỉ kiểm tra `model_path` là thư mục, chưa xác minh `model_type` thực sự là `rt_detr_v2` hoặc snapshot có đủ file cần thiết.

## 4. Dependency trên Kaggle

### 4.1. Các package được cài rõ ràng

Sáu notebook training chạy:

```python
python -m pip install --quiet --upgrade \
    'PyYAML>=6' \
    'transformers>=4.47,<6' \
    'ultralytics>=8.3'
```

Các notebook không cài rõ ràng:

- `torch`
- `torchvision`
- `Pillow`

Chúng đang dựa vào package có sẵn trong Kaggle runtime.

`kaggle_split_dataset.ipynb` không có cell cài dependency, dù sử dụng `yaml` và `PIL`.

### 4.2. Vấn đề với khoảng phiên bản

Các khoảng phiên bản hiện tại quá rộng và không bảo đảm khả năng tái lập:

- `transformers>=4.47,<6` có thể cài nhiều major/minor version khác nhau.
- RT-DETRv2 được tài liệu hóa rõ ràng trong Transformers 4.49; lower bound 4.47 không an toàn.
- `ultralytics>=8.3` không đảm bảo một bản 8.3 cũ hỗ trợ checkpoint YOLO26.
- Code ghi đè trực tiếp `trainer.optimizer_step` nội bộ của Ultralytics nên đặc biệt nhạy với thay đổi phiên bản.

Tài liệu RT-DETRv2 của Transformers 4.49:

<https://huggingface.co/docs/transformers/v4.49.0/en/model_doc/rt_detr_v2>

Nên pin phiên bản sau khi smoke test trên chính Kaggle image, ví dụ:

```python
subprocess.run(
    [
        sys.executable,
        '-m',
        'pip',
        'install',
        '--quiet',
        'PyYAML==6.0.2',
        'transformers==4.49.0',
        'ultralytics==8.4.115',
    ],
    check=True,
)
```

Đây là cấu hình đề xuất để kiểm thử, không phải bằng chứng rằng mọi Kaggle image đều tương thích tuyệt đối với đúng ba version trên.

### 4.3. Torch và TorchVision

Không nên tự ý nâng cấp `torch`/`torchvision` trong Kaggle nếu cặp có sẵn đã tương thích CUDA. Việc nâng cấp riêng một package có thể tạo binary mismatch.

PyTorch phát hành các phiên bản `torch` và `torchvision` theo từng cặp tương ứng:

<https://docs.pytorch.org/get-started/previous-versions/>

Cell kiểm tra môi trường nên in ít nhất:

```python
import torch
import torchvision
import transformers
import ultralytics

print({
    'torch': torch.__version__,
    'torchvision': torchvision.__version__,
    'transformers': transformers.__version__,
    'ultralytics': ultralytics.__version__,
    'cuda': torch.version.cuda,
})
```

### 4.4. Kaggle Internet

Nếu Kaggle Internet bị tắt, lệnh `pip install --upgrade` có thể thất bại vì pip vẫn cần truy cập package index.

Hai biến:

```python
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

chỉ buộc Hugging Face sử dụng file local. Chúng không làm pip hoạt động offline.

Có ba lựa chọn:

1. Bật Internet cho bước cài package.
2. Không chạy pip nếu Kaggle runtime đã có đúng phiên bản.
3. Upload wheel files trong Kaggle Dataset và cài từ đường dẫn local.

## 5. Resize và ảnh có nhiều kích thước

### 5.1. Chuỗi chuyển đổi bbox

Chuỗi chuyển đổi hiện tại:

```text
normalized YOLO source class_id,xc,yc,width,height
→ absolute source-image pixel xyxy (Faster R-CNN / RT-DETR adapter)
→ COCO absolute pixel x,y,width,height (RT-DETR only)
```

Không chuyển source label từ `xyxy` sang YOLO. Source đã là YOLO; staging chỉ validate và remap class. Faster R-CNN và RT-DETR mới chuyển YOLO sang pixel coordinates tại model adapter.

### 5.2. Letterbox

CNN và RT-DETR sử dụng:

```python
scale = min(image_size / width, image_size / height)
resized_width = round(width * scale)
resized_height = round(height * scale)
offset_x = (image_size - resized_width) // 2
offset_y = (image_size - resized_height) // 2
```

Bbox được biến đổi bằng cùng scale và offset:

```python
boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + offset_x
boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + offset_y
```

Kết quả:

- Không kéo giãn tỷ lệ ảnh.
- Không crop object.
- Ảnh ngang, dọc và vuông đều được đưa vào canvas vuông.
- Bbox được scale và dịch tương ứng với ảnh.

YOLO dùng loader native của Ultralytics. Với `rect=False`, ảnh được resize về square `imgsz` theo cơ chế giữ tỷ lệ/letterbox. Tài liệu mô tả `imgsz` tại:

<https://docs.ultralytics.com/modes/train>

### 5.3. Sai số làm tròn

Ảnh thực tế được resize tới:

```python
round(width * scale), round(height * scale)
```

nhưng bbox vẫn được nhân bằng `scale` lý tưởng. Tỷ lệ ảnh thực là:

```python
scale_x = resized_width / width
scale_y = resized_height / height
```

`scale_x` và `scale_y` có thể lệch nhẹ so với `scale`. Sai số thường dưới một pixel, không đáng kể với vehicle box nhưng nên sửa đối với biển số rất nhỏ.

Cách chính xác hơn:

```python
scale_x = resized_width / width
scale_y = resized_height / height

boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_x + offset_x
boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_y + offset_y
```

### 5.4. Ảnh hưởng đến biển số nhỏ

Resize không làm sai tọa độ bbox đáng kể, nhưng có thể làm mất thông tin hình ảnh.

Các kích thước hiện tại:

| Backend | Kích thước input |
| --- | ---: |
| YOLO | 1280 × 1280 |
| Faster R-CNN | 1024 × 1024 |
| RT-DETR | 640 × 640 |

Ảnh rất rộng hoặc có độ phân giải cao khi thu về `640×640` có thể khiến biển số chỉ còn vài pixel. Bbox vẫn đúng về hình học, nhưng model khó học hoặc phát hiện object. Bilinear interpolation cũng có thể làm mờ chi tiết của biển số nhỏ.

Cần thống kê kích thước plate sau resize, ví dụ số lượng bbox có:

- chiều rộng dưới 4, 8, 16 pixel;
- chiều cao dưới 4, 8, 16 pixel;
- diện tích dưới 32 hoặc 64 pixel vuông.

Nếu nhiều plate quá nhỏ ở 640, cần cân nhắc tăng `image_size`, dùng tiling/cropping có kiểm soát hoặc chọn model có feature map phù hợp hơn.

### 5.5. Thiếu inverse-letterbox

CNN và RT-DETR hiện lưu:

```python
'original_size': torch.tensor([self.image_size, self.image_size])
```

Tên `original_size` gây hiểu nhầm: đây là kích thước sau letterbox, không phải kích thước ảnh nguồn.

Do đó prediction của CNN và RT-DETR nằm trong hệ tọa độ `1024×1024` hoặc `640×640`.

- Khi tính metric nội bộ, prediction và target đều nằm trong hệ letterbox nên IoU vẫn nhất quán.
- Khi inference/deploy, output chưa được chuyển về tọa độ ảnh nguồn.
- YOLO native trả bbox trong tọa độ ảnh nguồn, nên output giữa ba backend hiện không cùng hệ tọa độ.

Dataset cần giữ:

```text
original_height
original_width
scale_x
scale_y
offset_x
offset_y
```

Phép đổi ngược:

```python
x_original = (x_letterbox - offset_x) / scale_x
y_original = (y_letterbox - offset_y) / scale_y
```

Sau đó clamp bbox theo kích thước ảnh nguồn.

## 6. Đánh giá riêng từng model

### 6.1. YOLO26n

Điểm đúng:

- Dataset YAML và class ID zero-based đúng.
- Input pretrained `.pt` phù hợp với Ultralytics.
- Ultralytics tự thay detection head theo `names` trong dataset YAML.
- Prediction khi evaluate được trả về hệ tọa độ ảnh nguồn.
- Resume từ native `last.pt` đúng với luồng chính thức của Ultralytics.

Rủi ro:

- Phiên bản `ultralytics>=8.3` quá rộng và lower bound không bảo đảm YOLO26.
- Monkey-patch `trainer.optimizer_step` là API nội bộ, dễ hỏng khi đổi phiên bản.
- `cache='ram'` có thể dùng nhiều host RAM.
- `imgsz=1280`, batch 24 hoặc fallback batch 12 có thể OOM trên T4/P100.
- Notebook tắt toàn bộ augmentation, không sai về mặt chạy nhưng có thể giảm khả năng tổng quát hóa.

### 6.2. Faster R-CNN ResNet-50 FPN v2

Điểm đúng:

- Kiến trúc phù hợp với object detection đa lớp.
- FPN có lợi cho object nhỏ hơn backbone đơn scale.
- Head có 7 output cho 6 nhãn và 2 output cho plate-only: đúng.
- Label được cộng `1` để dành class `0` cho background: đúng.
- Input tensor được chuẩn hóa về `[0, 1]`: đúng với TorchVision detection model.

Rủi ro:

- `pretrained_path` chỉ an toàn với state dict đúng kiến trúc/head COCO.
- Không kiểm tra phiên bản TorchVision hoặc cấu trúc checkpoint trước khi load.
- Input đã letterbox về `1024×1024`, sau đó còn đi qua `GeneralizedRCNNTransform`; kích thước hiện chia hết cho 32 nên thường không đổi thêm đáng kể.
- Prediction chưa inverse-letterbox về ảnh nguồn.
- Batch fallback 4 ở `1024×1024` vẫn có thể quá lớn trên một số GPU Kaggle.

### 6.3. RT-DETRv2 R50

Điểm đúng:

- Dùng local Hugging Face snapshot, phù hợp với chế độ offline.
- `ignore_mismatched_sizes=True` phù hợp cho việc thay classification head.
- Annotation được chuyển sang COCO `x,y,width,height` trước khi đưa vào image processor.
- `num_labels`, `id2label` và `label2id` phù hợp với hai task.

Rủi ro:

- `transformers>=4.47` không phải lower bound an toàn cho RT-DETRv2.
- `pretrained_path` phải là cả thư mục snapshot nhưng notebook chưa kiểm tra đủ file.
- Ảnh đã được letterbox trước khi image processor xử lý, tạo một pipeline khó theo dõi hơn cần thiết.
- `original_size` thực tế là post-letterbox size.
- Input `640×640` có nguy cơ làm plate nhỏ mất nhiều pixel nhất trong ba backend.

## 7. Split dataset

`kaggle_split_dataset.ipynb` hợp lệ về cú pháp và thực hiện:

- kiểm tra image/label stem khớp nhau;
- parse source normalized YOLO `class_id x_center y_center width height`;
- nhóm ảnh gần trùng bằng difference hash;
- nhóm thêm theo crop của class 5;
- giữ cả nhóm trong cùng một split để giảm leakage;
- tạo split gần tỷ lệ 80/10/10;
- copy file thật thay vì symlink vào Kaggle Output.

Các điểm cần lưu ý:

- Notebook không có cell cài `PyYAML`/`Pillow`.
- Ngưỡng perceptual hash có thể nhóm nhầm các plate crop rất giống nhau; nên kiểm tra thủ công một số group lớn.
- Không có kiểm tra rõ ràng rằng train, val và test đều không rỗng sau khi phân nhóm. Một duplicate group quá lớn có thể làm tỷ lệ split lệch mạnh.
- Split theo group là hướng đúng để hạn chế leakage giữa các ảnh gần trùng.

## 8. Metric và checkpoint

CNN và RT-DETR chọn checkpoint bằng hàm AP@0.50 tự cài đặt với 101 recall points.

YOLO chọn `best.pt` bằng fitness/metric native của Ultralytics. Vì vậy tiêu chí chọn best giữa ba backend chưa hoàn toàn tương đương.

Các hạn chế:

- Không tính AP@[0.50:0.95] chung cho cả ba backend.
- Metric cuối chỉ trả precision, recall, F1, IoU trung bình và accuracy tại một confidence/IoU threshold.
- Không trả per-class AP trong artifact cuối.
- Với bài toán 6 nhãn, aggregate metric có thể che khuất chất lượng riêng của plate.

Để so sánh công bằng nên dùng cùng một implementation COCO AP cho prediction đã chuyển về tọa độ ảnh nguồn của cả ba backend, đồng thời báo cáo:

- mAP@[0.50:0.95];
- AP50, AP75;
- AP từng class;
- plate AP và plate recall;
- vehicle macro AP;
- inference latency và peak VRAM.

## 9. Rủi ro Kaggle runtime

Các notebook được cấu hình theo RTX 6000 Ada 48 GiB, nhưng Kaggle thường có thể cấp GPU ít VRAM hơn.

Nhánh fallback chỉ xét tổng VRAM `< 40 GiB`, sau đó đặt batch cố định. Cách này chưa chắc tránh OOM:

- YOLO `1280`, batch 12 có thể quá lớn.
- Faster R-CNN `1024`, batch 4 có thể quá lớn.
- RT-DETR `640`, batch 4 vẫn cần kiểm chứng.

Nên bắt đầu với batch nhỏ hoặc cơ chế auto batch, sau đó tăng dần. Với YOLO có thể cân nhắc `batch=-1` hoặc một tỷ lệ VRAM nếu phiên bản đã pin hỗ trợ.

Notebook chỉ dùng `device=0`; nếu Kaggle cung cấp hai GPU, GPU thứ hai không được dùng.

## 10. Thứ tự sửa trước khi chạy

### Bắt buộc

1. Sửa lỗi ghi label trong cả 6 notebook training.
2. Pin phiên bản `transformers` và `ultralytics` đã kiểm thử.
3. In và kiểm tra phiên bản `torch`, `torchvision`, CUDA, Transformers và Ultralytics.
4. Upload đúng pretrained artifact và điền toàn bộ path placeholder.
5. Kiểm tra đầy đủ file trong RT-DETR snapshot.
6. Thêm inverse-letterbox cho prediction CNN/RT-DETR nếu output cần dùng trên ảnh nguồn.

### Nên làm

7. Dùng `scale_x` và `scale_y` thực tế sau rounding để transform bbox.
8. Giảm batch ban đầu cho Kaggle GPU.
9. Không dùng `cache='ram'` mặc định nếu chưa biết dung lượng ảnh sau decode.
10. Pin hoặc loại bỏ monkey-patch Ultralytics nội bộ.
11. Thêm visualization kiểm tra ảnh và bbox sau staging/letterbox.
12. Dùng chung COCO AP implementation cho cả ba backend.
13. Thống kê kích thước plate sau resize ở 640, 1024 và 1280.

## 11. Checklist trước khi bấm Run All

- [ ] Cell staging của cả 6 notebook compile thành công.
- [ ] Mỗi bbox trong output label nằm trên một dòng riêng.
- [ ] `DATA_ROOT`, `SPLIT_DATA_ROOT`, `PREPARED_ROOT`, `ARTIFACT_ROOT` và `OUTPUT_ROOT` đã được điền.
- [ ] YOLO path trỏ tới file `.pt` thật.
- [ ] CNN path trỏ tới state dict của Faster R-CNN ResNet-50 FPN v2.
- [ ] RT-DETR path trỏ tới thư mục có `config.json`, `preprocessor_config.json` và weights.
- [ ] Kaggle Internet bật cho pip hoặc dependency đã có sẵn/offline wheels đã attach.
- [ ] `torch` và `torchvision` là một cặp tương thích.
- [ ] Transformers hỗ trợ `rt_detr_v2`.
- [ ] Ultralytics hỗ trợ checkpoint YOLO26.
- [ ] Một batch sample đã được visualize cùng bbox sau resize.
- [ ] Không có bbox zero-area hoặc nằm ngoài ảnh.
- [ ] Batch size phù hợp VRAM thực tế.
- [ ] Prediction CNN/RT-DETR được đổi về tọa độ ảnh gốc khi export/inference.

## 12. Tái kiểm tra sau pull `a2d292a`

Repo được tái kiểm tra sau khi fast-forward từ commit `1d44cfc` lên `a2d292a` (`feat: update notebooks`). Pull này chỉ sửa 6 notebook training; notebook split, source code trong `src/`, config và tài liệu không đổi.

### 12.1. Những cải thiện đã có trong pull mới

- Validation và test được evaluate riêng thay vì chỉ trả test metrics.
- `map50` được thêm vào kết quả evaluate chung.
- YOLO có custom `DetectionTrainer` để chọn `best.pt` và early stopping theo validation mAP50.
- YOLO lưu marker `checkpoint_selection_metric.txt` để không resume một run từng dùng checkpoint metric khác.
- Summary YOLO có thêm `best_epoch`, `best_score` và tên checkpoint-selection metric.
- Artifact metrics chứa cả `validation_metrics` và `test_metrics`.

Cách truyền một custom `DetectionTrainer` vào `model.train(trainer=...)` phù hợp với API Ultralytics hiện hành:

<https://docs.ultralytics.com/guides/custom-trainer>

Tuy nhiên, các thay đổi trên chưa làm notebook sẵn sàng chạy vì những lỗi chặn chạy và vấn đề tính đúng bên dưới vẫn còn.

### 12.2. Lỗi chặn chạy cũ vẫn chưa được sửa

Compile tĩnh từng code cell sau pull vẫn cho thấy 5 notebook có:

```text
SyntaxError: unterminated string literal (detected at line 85)
```

Các notebook vẫn lỗi:

- `kaggle_cnn_plate_only.ipynb`
- `kaggle_cnn_vehicle_and_plate.ipynb`
- `kaggle_transformer_vehicle_and_plate.ipynb`
- `kaggle_yolo_plate_only.ipynb`
- `kaggle_yolo_vehicle_and_plate.ipynb`

`kaggle_transformer_plate_only.ipynb` vẫn dùng `''.join(records)`, nên nhiều bbox trong một ảnh sẽ bị nối thành một dòng label không hợp lệ.

Sửa bắt buộc cho cả 6 notebook:

```python
(output_labels / f'{stem}.txt').write_text(
    '\n'.join(records) + ('\n' if records else ''),
    encoding='utf-8',
)
```

### 12.3. Thiếu `import shutil`

Kiểm tra Pyflakes trên source notebook xác nhận cả 6 notebook training sử dụng tên `shutil` nhưng không import.

Các vị trí sử dụng:

```python
shutil.copy2(native_best, canonical_best)
shutil.make_archive(...)
```

Ảnh hưởng:

- Hai notebook YOLO chắc chắn nhận `NameError` sau khi training hoàn thành, tại bước copy native `best.pt` sang canonical `best.pt`.
- CNN/RT-DETR nhận `NameError` nếu `CREATE_ARTIFACT_ZIP=True` và chạy bước tạo archive tổng.
- Đây là lỗi đặc biệt tốn kém vì với YOLO nó chỉ xuất hiện sau một training run dài.

Cần thêm ở đầu phần imports:

```python
import shutil
```

### 12.4. Hàm mAP50 của CNN/RT-DETR match ground truth sai

Hàm `detection_map50` hiện thực hiện:

```python
ious = box_iou(box, gt_boxes)
best_iou, best_index = ious.max(0)
correct = bool(best_iou >= 0.5) and not bool(
    matched[image_index][best_index]
)
```

Code chọn ground truth có IoU cao nhất trước rồi mới kiểm tra ground truth đó đã match hay chưa.

Phản ví dụ:

```text
IoU với GT đã match:    0.90
IoU với GT chưa match:  0.80
```

Prediction này phải được match với GT chưa dùng có IoU 0.80, nhưng code hiện tại trả false positive vì GT có IoU 0.90 đã được dùng.

Hậu quả:

- AP50 có thể bị đánh giá thấp trên ảnh có các object gần/chồng nhau.
- CNN/RT-DETR có thể chọn sai best checkpoint.
- YOLO dùng native mAP50 còn CNN/RT-DETR dùng implementation có lỗi, nên ba backend mới chỉ thống nhất tên metric, chưa thống nhất cách tính metric.

Cách sửa nguyên tắc:

```python
available = ~matched[image_index]
available_indices = available.nonzero(as_tuple=False).flatten()

if not len(available_indices):
    # false positive
else:
    available_ious = box_iou(box, gt_boxes[available_indices])
    best_iou, local_index = available_ious.max(0)
    best_index = available_indices[local_index]
```

Sau đó chỉ đánh dấu TP khi `best_iou >= 0.5`.

### 12.5. Split chưa stratify theo 6 lớp

`kaggle_split_dataset.ipynb` nhóm ảnh gần trùng để chống leakage, nhưng hàm `assignment_cost` chỉ tối ưu tổng số ảnh theo tỷ lệ 80/10/10:

```python
projected[candidate] += len(group)
```

Nó không cân bằng:

- số object mỗi class;
- số ảnh có từng class;
- số plate;
- phân bố các vehicle class hiếm như bus, van và truck.

Hậu quả có thể xảy ra:

- Một class có annotation trong toàn dataset nhưng không xuất hiện trong validation hoặc test.
- Macro mAP phụ thuộc mạnh vào một split ngẫu nhiên.
- Checkpoint selection không đo được các lớp thiếu trong validation.
- So sánh giữa ba model không phản ánh đủ bài toán 6 lớp.

Notebook staging có in class inventory sau split nhưng không abort khi class bị thiếu.

Nên mở rộng assignment cost để xét cả size và class histogram của từng group, sau đó validate rằng mọi class đủ dữ liệu đều có mặt trong train/val/test. Nếu một class quá hiếm để có mặt ở cả ba split, cần báo rõ thay vì im lặng tiếp tục.

### 12.6. Resize vẫn chưa inverse về tọa độ ảnh nguồn

Pull mới không thay đổi pipeline resize.

Kết quả kiểm tra công thức với 200.000 kích thước ảnh ngẫu nhiên cho mỗi target size 640, 1024 và 1280:

- Với kích thước ảnh thực tế từ 64 đến 8000 pixel, sai lệch lớn nhất giữa scale lý tưởng và kích thước ảnh sau `round()` xấp xỉ 0.5 pixel.
- Letterbox vẫn đúng về nguyên tắc: giữ aspect ratio, không crop và transform bbox bằng cùng scale/offset.

Tuy nhiên vẫn còn hai vấn đề:

1. Bbox dùng `scale` lý tưởng trong khi ảnh dùng `round(width * scale)` và `round(height * scale)`. Nên dùng `scale_x = resized_width / width` và `scale_y = resized_height / height`.
2. `original_size` của CNN/RT-DETR vẫn bị gán thành `[image_size, image_size]`, tức post-letterbox size, không phải ảnh nguồn.

Prediction CNN/RT-DETR vì vậy vẫn nằm trong hệ tọa độ 1024×1024 hoặc 640×640. Chưa có inverse-letterbox để trả bbox về ảnh nguồn. Metric nội bộ vẫn nhất quán vì prediction và target cùng hệ letterbox, nhưng inference output không cùng hệ tọa độ với YOLO.

### 12.7. Artifact RT-DETR chưa tự chứa

ZIP artifact hiện chỉ chứa:

```text
best.pt
evaluation_metrics.json
```

Nó không chứa:

- Hugging Face `config.json`;
- `preprocessor_config.json`;
- processor metadata;
- inverse-letterbox metadata;
- inference entry point.

Checkpoint RT-DETR trong notebook chỉ chứa `model.state_dict()` cùng training config, không chứa đầy đủ Hugging Face architecture/processor configuration.

Vì vậy RT-DETR artifact không thể được dùng offline độc lập nếu không còn pretrained snapshot gốc. Cần package model bằng `save_pretrained()` cho cả detector và image processor, hoặc lưu đủ config để tái tạo model chính xác.

### 12.8. Checkpoint notebook CNN/RT-DETR không tương thích trực tiếp với `src`

Notebook lưu state bằng key:

```python
'model': model.state_dict()
```

Trong khi `src/experiments/models/model.py` tìm:

```python
checkpoint.get('state_dict', checkpoint)
```

Nếu đưa trực tiếp `best.pt` từ notebook vào `ObjectDetection.load()`, loader sẽ coi toàn bộ checkpoint payload là state dict và `load_state_dict()` sẽ thất bại do các key như `model_key`, `task`, `optimizer`, `scheduler`, `scaler`.

Cần thống nhất một checkpoint contract hoặc bổ sung loader nhận cả:

```text
model
model_state
state_dict
```

### 12.9. Tên plate và data contract giữa notebook, config và `src` không thống nhất

Notebook dùng:

```text
license_plate_2line
source class 5 -> output class 0 cho plate-only
```

Config và `src` hiện dùng:

```text
license_plate
source classes 0,1 -> output class 0
```

Ngoài ra config vẫn đánh dấu `vehicle_and_plate.available: false`, trái với 6 notebook đang chuẩn bị train bài toán 6 nhãn.

`ObjectDetection` trong `src` mặc định yêu cầu `plate_class_name='license_plate'`. Nếu truyền trực tiếp class names của notebook (`license_plate_2line`) mà không override `plate_class_name`, constructor sẽ báo lỗi.

Không nên dùng lẫn notebook artifact, config hiện tại và runner trong `src` cho đến khi hợp đồng class name/class ID được thống nhất.

### 12.10. Notebook vehicle-and-plate chưa tạo output end-to-end

Ba notebook `vehicle_and_plate` chỉ huấn luyện detector đa lớp và đánh giá object-level detection. Chúng chưa:

- chọn plate tốt nhất;
- liên kết plate với vehicle chứa nó;
- trả `vehicle_type`;
- báo end-to-end success rate của task 1.

Logic association có trong `src/experiments/models/model.py`, nhưng artifact notebook hiện chưa tương thích trực tiếp với loader `src` như phần trên.

Training detector đa lớp vẫn hợp lệ, nhưng notebook chưa hoàn thành output contract end-to-end mô tả trong `docs/MODEL_SELECTION.md`.

### 12.11. Resume CNN/RT-DETR chưa tái lập và chưa validate đầy đủ

Checkpoint notebook có lưu model, optimizer, scheduler và scaler nhưng không lưu/khôi phục:

- Python random state;
- PyTorch CPU RNG state;
- CUDA RNG states;
- DataLoader generator state;
- `patience_count` của early stopping.

Sau resume:

- augmentation/sampling sequence có thể khác;
- early stopping bắt đầu đếm lại từ 0;
- không thể xem run resumed là tái lập chính xác run liên tục.

Notebook cũng chưa xác minh `model_key`, task, class mapping và config hiện tại trước khi load resume checkpoint. Strict state loading bắt được một số mismatch về shape nhưng không bắt được mọi thay đổi ngữ nghĩa, ví dụ đổi tên class trong khi số class giữ nguyên.

Phần `src/experiments/checkpointing.py` đã có thiết kế tốt hơn cho RNG và kiểm tra task/class, nhưng notebook không sử dụng implementation đó.

### 12.12. Dependency Kaggle vẫn chưa ổn định

Pull mới không thay đổi cell cài đặt:

```text
PyYAML>=6
transformers>=4.47,<6
ultralytics>=8.3
```

Các vấn đề cũ còn nguyên:

- Không pin exact version.
- Transformers lower bound chưa an toàn cho RT-DETRv2.
- Ultralytics lower bound chưa bảo đảm YOLO26 và custom-trainer behavior hiện tại.
- Không in version `torchvision`, `transformers` hoặc `ultralytics`.
- Không kiểm tra compatibility của `torch`/`torchvision`.
- `pip install --upgrade` cần Internet.
- Cả 6 notebook cài thư viện của cả ba backend dù mỗi notebook chỉ chạy một backend.

Vì pull mới phụ thuộc thêm vào custom `DetectionTrainer` và cấu trúc `train_metrics` trong YOLO checkpoint, pin Ultralytics trở nên quan trọng hơn trước.

### 12.13. Các rủi ro runtime khác vẫn còn

- YOLO dùng `cache='ram'`, có thể đầy host RAM sau khi decode dataset ảnh lớn.
- Batch fallback vẫn có thể OOM trên T4/P100, đặc biệt YOLO 1280 batch 12 và Faster R-CNN 1024 batch 4.
- Notebook chỉ sử dụng `device=0`; không sử dụng GPU thứ hai nếu Kaggle cấp multi-GPU.
- Test set được evaluate tự động sau mỗi training run. Nếu dùng kết quả test để điều chỉnh model/hyperparameter, test leakage sẽ xảy ra.
- `cudnn.benchmark=True` trong khi notebook không bật deterministic algorithms.
- Tất cả notebook hiện có `execution_count=None` và không có saved outputs, nên repo chưa chứa bằng chứng rằng notebook đã chạy end-to-end thành công.
- Repo không có automated tests cho notebook/data conversion/checkpoint contract.

### 12.14. Trạng thái sau tái kiểm tra

| Hạng mục | Trạng thái sau pull |
| --- | --- |
| Tách validation/test metrics | Đã giải quyết |
| Ghi thêm mAP50 | Đã giải quyết |
| YOLO chọn best theo mAP50 | Đã cải thiện |
| Ngăn resume YOLO khác checkpoint metric | Đã giải quyết |
| Syntax cell staging | Chưa giải quyết |
| Ghi label nhiều bbox | Chưa giải quyết |
| Thiếu `shutil` | Chưa giải quyết |
| AP matching CNN/RT-DETR | Chưa giải quyết |
| Stratified split cho 6 lớp | Chưa giải quyết |
| Pin dependency Kaggle | Chưa giải quyết |
| Validate pretrained artifact | Chưa giải quyết |
| Inverse-letterbox | Chưa giải quyết |
| RT-DETR artifact tự chứa | Chưa giải quyết |
| Checkpoint notebook tương thích `src` | Chưa giải quyết |
| Thống nhất `license_plate`/`license_plate_2line` | Chưa giải quyết |
| Vehicle–plate association trong notebook | Chưa giải quyết |
| Resume reproducibility | Chưa giải quyết |
| Automated tests/saved execution evidence | Chưa giải quyết |

## Kết luận cuối

Thiết kế tổng thể của ba backend phù hợp với hai bài toán 6 nhãn và plate-only. Class mapping và phần lớn chuỗi biến đổi bbox đúng về mặt hình học. Tuy nhiên, trạng thái hiện tại chưa runnable do lỗi ghi label trong cả 6 notebook training.

Sau khi sửa lỗi chặn chạy, các ưu tiên tiếp theo là ổn định dependency Kaggle, xác thực pretrained artifact, giảm rủi ro OOM và bổ sung inverse-letterbox cho CNN/RT-DETR. Chỉ sau các bước đó mới nên bắt đầu training dài hạn.

## 13. Trạng thái sau đợt khắc phục notebook

Các thay đổi đã được áp dụng đồng bộ cho sáu notebook training và notebook
split:

- sửa cú pháp ghi label và bảo đảm mỗi bbox nằm trên một dòng;
- thêm `shutil` và regression test compile từng code cell;
- dùng cùng implementation AP của Ultralytics cho AP50, AP75 và
  mAP@[0.50:0.95] của cả ba backend;
- báo cáo AP từng class, metric từng class, plate recall, vehicle macro AP,
  latency và peak VRAM;
- chọn checkpoint theo validation mAP50 và không dùng test để chọn model;
- dùng `scale_x`/`scale_y` thực tế, lưu metadata letterbox và inverse prediction
  CNN/RT-DETR về pixel ảnh nguồn;
- pin `PyYAML==6.0.2`, `transformers==4.49.0` và
  `ultralytics==8.4.115`, đồng thời in version runtime;
- kiểm tra cấu trúc checkpoint Faster R-CNN, RT-DETR snapshot và YOLO detect;
- lưu RNG state, early-stopping counter và kiểm tra contract khi resume
  CNN/RT-DETR;
- package RT-DETR bằng `save_pretrained()` cùng processor/config;
- thêm `model_metadata.json` và `test_predictions.json` vào artifact;
- split vẫn giữ similarity group nguyên vẹn nhưng nay tối ưu thêm object/image
  histogram theo class và bắt buộc class đủ ít nhất ba group phải có mặt trong
  cả train/val/test;
- đồng bộ tên plate thành `license_plate_2line`, remap source `5 -> 0` cho
  plate-only và cho phép task `vehicle_and_plate` trong config/source;
- bổ sung preview bbox và thống kê kích thước plate sau resize.

Kiểm tra tĩnh hiện tại:

| Hạng mục | Trạng thái |
| --- | --- |
| JSON notebook | Đạt |
| Compile toàn bộ code cell | 10/10 notebook hiện có đạt; 7/7 notebook pipeline đạt |
| Regression tests notebook/config/staging | Đạt |
| `git diff --check` | Đạt |
| Chạy training end-to-end trên Kaggle GPU | Chưa thực hiện |
| Xác nhận VRAM/thời gian với dataset và weights thật | Chưa thực hiện |

Các path vẫn cố ý để `None`; người chạy phải điền Kaggle Input/Working paths và
đính kèm đúng pretrained artifacts. Việc compile và kiểm tra tĩnh không thay thế
cho một lần chạy end-to-end ngắn trên đúng Kaggle image trước khi train dài hạn.

## 14. Tái kiểm tra sau pull `f56d3de`

Repo được kiểm tra lại tại commit `f56d3de` (`bugfix: fix bug lan 1`). Worktree
sạch tại thời điểm review. Đây vẫn là review tĩnh; không có dataset và pretrained
artifact thật để chạy training trên Kaggle GPU.

### 14.1. Kết quả kiểm tra tự động

Các lệnh kiểm tra hiện tại đều đạt:

```text
python tests/compile_notebooks.py
  compiled_notebooks=7 failures=0

python -m unittest discover -s tests -v
  Ran 8 tests - OK

python -m compileall -q src tests
  OK

git diff --check
  OK
```

Pyflakes không tìm thấy undefined name trong `src/` hoặc `tests/`. Trong notebook
còn 24 cảnh báo mức cleanup như unused import/redefinition, không phải lỗi chặn
chạy. Cả 7 notebook pipeline đều không có execution count hoặc saved output, nên
repo vẫn chưa chứa bằng chứng Run All thành công.

### 14.2. Bảng trạng thái chính thức

Quy ước trạng thái:

- `SOLVED`: lỗi cũ đã được sửa và có kiểm tra tĩnh/regression test tương ứng.
- `PARTIALLY SOLVED`: đã có bản sửa nhưng hợp đồng vẫn chưa đầy đủ.
- `UNRESOLVED`: chưa được sửa hoặc chưa có bằng chứng cần thiết để đóng vấn đề.

#### Các vấn đề đã `SOLVED`

| Hạng mục cũ | Trạng thái tại `f56d3de` |
| --- | --- |
| Syntax ghi label và nhiều bbox bị nối liền | `SOLVED` |
| Thiếu `shutil` | `SOLVED` |
| AP match vào ground truth đã dùng | `SOLVED` |
| Thiếu AP50/AP75/mAP50-95 và per-class AP chung | `SOLVED` |
| Bbox dùng scale lý tưởng thay vì scale sau rounding | `SOLVED` |
| Prediction CNN/RT-DETR chưa về tọa độ ảnh nguồn | `SOLVED` |
| RT-DETR artifact thiếu config/processor | `SOLVED` — dùng `save_pretrained()` |
| Checkpoint notebook không tương thích loader `src` | `SOLVED` cho inference checkpoint |
| Sai khác `license_plate`/`license_plate_2line` | `SOLVED` |
| Dependency notebook dùng khoảng phiên bản quá rộng | `SOLVED` — exact pin trong notebook |
| Không kiểm tra loại/cấu trúc pretrained | `SOLVED` ở mức structural validation |

#### Các vấn đề chưa được đóng

| Hạng mục | Trạng thái tại `f56d3de` | Lý do chưa đóng |
| --- | --- | --- |
| Split chỉ cân bằng số ảnh | `PARTIALLY SOLVED` | Đã group/class-aware nhưng vẫn là heuristic, chưa bảo đảm đúng tỷ lệ histogram |
| Không có output vehicle type | `PARTIALLY SOLVED` | Đã có output một cặp, chưa hỗ trợ association đa vehicle/plate |
| Resume notebook không lưu patience/RNG | `PARTIALLY SOLVED` | Đã lưu phần chính, chưa khóa toàn config và DataLoader state |
| Không có automated regression tests | `PARTIALLY SOLVED` | Đã có 8 test nhưng phần lớn là compile/source contract |
| Chạy end-to-end trên Kaggle | `UNRESOLVED` | Chưa có smoke test với GPU, dataset và pretrained thật |
| Kaggle pip khi Internet tắt | `UNRESOLVED` | Chưa có nhánh cài wheel local hoặc bỏ qua pip theo version có sẵn |
| Test-set leakage trong quy trình tuning | `UNRESOLVED` | Notebook vẫn tự động evaluate test ngay sau training |

Việc dùng `ap_result[5]` cho AP và `ap_result[6]` cho class ID khớp API
`ap_per_class` của đúng bản `ultralytics==8.4.115`. Custom YOLO trainer cũng khớp
chữ ký `validate()` và `optimizer_step()` của bản đã pin. Vì đã pin exact version,
phần phụ thuộc API nội bộ này hiện nhất quán về mặt source.

### 14.3. Resize và bbox sau bản sửa

Pipeline hiện tại đúng về hình học:

- Faster R-CNN nhận ảnh gốc; `GeneralizedRCNNTransform` tự resize giữ aspect ratio
  với `min_size=800`, `max_size=1333`, và output được post-process về size ảnh vào.
- RT-DETR nhận ảnh letterbox `640x640`; bbox dùng đúng `scale_x`, `scale_y`, offset
  thực tế sau rounding.
- Prediction RT-DETR được decode trong canvas 640 rồi inverse-letterbox và clamp
  về chiều cao/rộng ảnh nguồn.
- YOLO dùng loader/post-process native và trả bbox theo pixel ảnh nguồn.
- Metric chung vì vậy so sánh prediction và target trong cùng hệ tọa độ nguồn.

Kết luận: ảnh đầu vào nhiều size không còn làm bbox bị scale sai theo code hiện
tại. Resize vẫn có thể làm mất chi tiết thị giác của plate nhỏ; đây là vấn đề chất
lượng input chứ không phải lỗi tọa độ bbox.

### 14.4. Pretrained input và dependency Kaggle

Ba loại pretrained hiện được nhập như sau:

- YOLO: file local `.pt`; code kiểm tra file tồn tại và model có task `detect`.
- CNN: file state dict Faster R-CNN ResNet-50 FPN v2 với COCO head 91 class; code
  kiểm tra một số key quan trọng và kích thước classification head trước khi đổi
  sang head 6/1 nhãn.
- RT-DETRv2: thư mục local có `config.json`, `preprocessor_config.json` và ít nhất
  một file weights; code kiểm tra `model_type` là `rt_detr` hoặc `rt_detr_v2` và
  dùng `local_files_only=True`.

Cell môi trường của mỗi notebook cài:

```text
PyYAML==6.0.2
transformers==4.49.0
ultralytics==8.4.115
```

Notebook dựa vào `torch`, `torchvision`, NumPy và Pillow có sẵn trong Kaggle rồi
in version runtime để người chạy đối chiếu. `torch==2.13.0` và
`torchvision==0.28.0` là một cặp phát hành tương ứng; Ultralytics 8.4.115 có phát
hành chính thức và hỗ trợ YOLO26.

Vấn đề còn lại: cell `pip install` vẫn cần Kaggle Internet hoặc wheel local.
`HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` chỉ chặn truy cập Hugging Face Hub,
không làm pip hoạt động offline.

### 14.5. Danh sách vấn đề cũ chưa được fix hoàn toàn

#### A. `UNRESOLVED` — chưa có Kaggle smoke test thật — mức cao

Compile/contract test không kiểm tra được CUDA kernel, mức VRAM, DataLoader worker,
tốc độ I/O, nội dung checkpoint hoặc sự tương thích của Kaggle image thực tế. Cần
chạy tối thiểu 1 epoch trên một subset nhỏ cho cả ba backend trước khi train 50
epoch.

#### B. `PARTIALLY SOLVED` — output vehicle–plate chỉ hỗ trợ một cặp mỗi ảnh — mức trung bình

`format_task_predictions()` chọn đúng một plate có confidence cao nhất. Vehicle
được chọn là bbox nhỏ nhất chứa tâm plate; nếu không có bbox chứa tâm, code fallback
sang vehicle có confidence cao nhất trong toàn ảnh. Với ảnh có nhiều vehicle/plate,
fallback này có thể ghép sai và các plate còn lại bị bỏ. Object-detection metrics
vẫn tính mọi bbox, nhưng `test_predictions.json` chưa phải output association đa
object đầy đủ.

#### C. `PARTIALLY SOLVED` — resume chưa khóa toàn bộ training contract — mức thấp đến trung bình

Notebook kiểm tra `model_key`, task và class names, nhưng chưa từ chối resume khi
thay đổi các giá trị ngữ nghĩa như image size, pretrained architecture/path,
optimizer hoặc learning rate. Checkpoint đã lưu config nhưng chưa so sánh config
đó với config hiện tại. Ngoài ra DataLoader worker/generator state không được lưu
riêng; với augmentation hiện đang tắt thì ảnh hưởng nhỏ, nhưng chưa phải tái lập
bit-for-bit.

#### D. `PARTIALLY SOLVED` — automated tests còn thiên về contract chuỗi — mức thấp

Các test notebook hiện chủ yếu kiểm tra fragment source tồn tại và cell compile.
Chúng chưa thực thi trực tiếp:

- round-trip bbox trên nhiều aspect ratio;
- CNN và RT-DETR collator bằng processor/model thật;
- artifact save/load cho cả ba backend;
- custom YOLO trainer với đúng package đã pin;
- trường hợp nhiều plate/vehicle trong một ảnh;
- split trên dataset giả có class hiếm và duplicate group lớn.

#### E. `PARTIALLY SOLVED` — split vẫn là heuristic — mức thấp

Split mới bảo đảm group gần trùng không bị tách và yêu cầu coverage khi một class
có mặt trong ít nhất ba similarity group. Nó không bảo đảm histogram mỗi class đạt
đúng tỷ lệ 80/10/10. Cần kiểm tra `split_manifest.json` và class inventory; các
group rất lớn hoặc class hiếm vẫn có thể làm validation/test lệch đáng kể.

#### F. `UNRESOLVED` — test set vẫn được evaluate tự động — rủi ro quy trình

Notebook tách validation để chọn checkpoint đúng, nhưng vẫn tính và ghi test
metrics ngay sau training. Không dùng các số test này để lặp hyperparameter/model
selection; nếu dùng, test set sẽ trở thành validation thứ hai.

#### G. `UNRESOLVED` — cài dependency khi Kaggle Internet tắt — mức trung bình

Cell `pip install` vẫn cần package index. Hai biến offline của Hugging Face không
giúp pip cài package. Chưa có nhánh dùng wheel từ Kaggle Dataset hoặc kiểm tra đúng
version đã có sẵn rồi bỏ qua cài đặt.

### 14.6. Danh sách vấn đề mới phát hiện tại `f56d3de`

#### NEW-1. `requirements.txt` không khớp môi trường notebook/source — mức trung bình

`requirements.txt` hiện không có `transformers` và `ultralytics`, trong khi source
và notebook cần hai package này. File cũng pin `PyYAML==6.0.3`, khác
`PyYAML==6.0.2` trong notebook. Cell Kaggle tự cài đủ ba package trực tiếp nên lỗi
này không chặn chính notebook khi Internet bật, nhưng `pip install -r
requirements.txt` chưa tái tạo được môi trường chạy toàn repo.

Trạng thái: `UNRESOLVED`.

#### NEW-2. `imgsz=640` có thể làm plate nhỏ mất thông tin — mức trung bình

YOLO trước đây dùng 1280 nhưng hiện giảm xuống 640 để giảm VRAM; RT-DETR cũng dùng
640. Bbox vẫn đúng sau resize, nhưng plate nhỏ có thể chỉ còn vài pixel. Notebook
đã sinh `plate_size_stats.json`, song chưa có ngưỡng abort hoặc tự chọn image size.
Cần đọc thống kê thật trước training. Nếu nhiều plate có chiều cao dưới 8–16 pixel,
nên thử 960/1280, tiling hoặc crop strategy và giảm batch tương ứng.

Trạng thái: `UNRESOLVED` cho đến khi có thống kê dataset thật và smoke test.

#### NEW-3. Resume trong runner `src/` làm mất early-stopping counter — mức trung bình

`TorchDetectionTrainer` khởi tạo lại `epochs_without_improvement = 0` sau resume,
nên early-stopping patience của runner source chưa được phục hồi như trong notebook.

Trạng thái: `UNRESOLVED`.

#### NEW-4. Association có thể fallback sang vehicle không liên quan — mức trung bình

Khi không có vehicle chứa tâm plate, code chọn vehicle có confidence cao nhất trong
toàn ảnh. Với ảnh nhiều vehicle, kết quả có thể ghép plate với sai vehicle. Đây là
phần chưa được thấy khi output vehicle type còn hoàn toàn thiếu ở bản cũ.

Trạng thái: `UNRESOLVED`.

### 14.7. Kết luận tại commit hiện tại

Không còn lỗi tĩnh bắt buộc nào đã biết ngăn 7 notebook pipeline bắt đầu chạy.
Mapping 6 nhãn và plate-only, pretrained adapters, resize bbox, inverse-letterbox,
metric và artifact đã được sửa đúng đáng kể. Có thể chuyển sang Kaggle smoke test,
nhưng chưa nên bấm training dài 50 epoch ngay.

Thứ tự an toàn:

1. Điền path và attach đúng pretrained artifacts.
2. Bật Internet cho cell pip hoặc attach wheel local.
3. Chạy split và kiểm tra manifest, staging preview, `plate_size_stats.json`.
4. Chạy 1 epoch/subset cho từng backend với `CREATE_ARTIFACT_ZIP=True`.
5. Load lại artifact, inference vài ảnh nhiều aspect ratio và vẽ bbox lên ảnh gốc.
6. Chỉ sau khi các bước trên đạt mới chạy full dataset/50 epoch.

## 15. Trạng thái readiness cho lượt training 50 epochs

Phần này thay thế các kết luận vận hành cũ ở phần 1–14. Mỗi notebook thực hiện
preflight bắt buộc, sau đó chạy smoke test cô lập trước khi khởi tạo training dài.
Smoke test được bật mặc định bằng `RUN_SMOKE_TEST=True` và có thể tắt thủ công sau
khi một môi trường Kaggle cụ thể đã được xác nhận ổn định.

### 15.1. Cấu hình input cuối cùng

| Backend | Cấu hình đầu vào |
| --- | --- |
| YOLO26n | `imgsz=640`, `rect=False`: tensor letterbox cố định `640x640` |
| RT-DETRv2 | image processor `height=640`, `width=640` |
| Faster R-CNN | ảnh gốc; transform nội bộ giữ tỷ lệ với `min_size=800`, `max_size=1333` |

Faster R-CNN không còn letterbox ảnh thành `1024x1024` trước model, do đó không
còn resize hai lần. YOLO và RT-DETR giữ cấu hình 640 phù hợp với pretrained
recipe đang sử dụng.

### 15.2. Các thay đổi để chạy dài an toàn hơn

- Cả sáu notebook khóa `epochs=50`; preflight dừng ngay nếu cấu hình bị đổi khác.
- Cả sáu notebook chạy smoke test trước training chính. CNN/RT-DETR thực hiện một
  batch forward–backward có AMP, grad clip và một batch inference; YOLO chạy một
  epoch trên `SMOKE_TEST_FRACTION=0.05`. Artifact smoke nằm dưới `smoke_tests/`,
  tách biệt khỏi checkpoint chính; notebook dừng ngay nếu loss/gradient/output hoặc
  checkpoint smoke không hợp lệ. Seed được reset sau smoke để không đổi trạng thái
  khởi tạo của lượt training chính.
- Preflight kiểm tra cấu trúc train/val/test, image-label stem, cú pháp và miền
  tọa độ label, class coverage, split isolation và tối thiểu 5 GiB disk trống.
- Notebook split chấp nhận ảnh không có bbox biển số và label rỗng như negative
  sample hợp lệ. Dòng annotation có diện tích bằng 0 được loại riêng, thống kê trong
  `split_manifest.json`, còn label đầu ra được ghi lại ở dạng source XYXY đã làm sạch.
- `plate_size_stats.json` được tạo trước training. Notebook cảnh báo nếu hơn 25%
  plate của một split có chiều cao dưới 8 pixel sau resize; cảnh báo không tự ý
  đổi input size hoặc chặn baseline đã được cấu hình.
- Dependency chỉ được cài khi version hiện có không đúng. Khi Kaggle Internet
  tắt, có thể đặt `LOCAL_WHEEL_DIR` tới thư mục wheel đã upload; nếu không có
  Internet lẫn wheel, notebook dừng với thông báo rõ ràng trước training.
- Version được khóa ở `PyYAML==6.0.2`, `transformers==4.49.0` và
  `ultralytics==8.4.115`. `requirements.txt` đã được đồng bộ với notebook.
- Resume CNN/RT-DETR so sánh cả training config đã lưu. Resume YOLO có
  `run_contract.json`; notebook từ chối resume nếu model, task, class hoặc
  hyperparameter thay đổi.
- Notebook và runner trong `src/` lưu/khôi phục early-stopping counter, Python,
  Torch, CUDA RNG và DataLoader generator state. Với augmentation đang tắt,
  resume giữ được thứ tự batch của epoch tiếp theo.
- Output giữ các field của detection chính để tương thích ngược và thêm
  `associations`, chứa mọi plate vượt confidence threshold cùng vehicle nhỏ nhất
  chứa tâm plate. Không có vehicle hình học hợp lệ thì association trả
  `vehicle_type=None`, không ghép fallback sang vehicle khác.
- Split candidate được chấm bằng size, object histogram và class-image histogram.
  Sai lệch thực tế so với 80/10/10 được ghi vào `split_manifest.json`; nếu group
  bất khả phân làm sai lệch quá 5 điểm phần trăm, notebook in cảnh báo cụ thể.
- `EVALUATE_TEST_AFTER_TRAINING=False` là mặc định để test không bị xem trong lúc
  tuning. Chỉ bật `True` một lần sau khi khóa baseline/hyperparameter; checkpoint
  luôn chỉ được chọn bằng validation mAP50.

### 15.3. Preflight và điều kiện Run All

Trước khi bấm Run All, chỉ sửa cell cấu hình đầu tiên:

```python
SPLIT_DATA_ROOT = "/kaggle/input/..."       # output của notebook split
ARTIFACT_ROOT = "/kaggle/working/artifacts"
PREPARED_ROOT = "/kaggle/working/prepared"
OUTPUT_ROOT = "/kaggle/working/output"
TRAINING_CONFIG[SELECTED_MODEL]["pretrained_path"] = "/kaggle/input/..."
```

Nếu Internet tắt và runtime chưa có đúng dependency:

```python
LOCAL_WHEEL_DIR = "/kaggle/input/object-detection-wheels"
```

Không tái sử dụng `ARTIFACT_ROOT` từ một cấu hình cũ khác. Contract resume sẽ cố
ý dừng để tránh tiếp tục nhầm optimizer, learning rate, image size hoặc model.

### 15.4. Kết quả kiểm tra tĩnh hiện hành

| Hạng mục | Trạng thái |
| --- | --- |
| Notebook JSON hợp lệ | Đạt |
| Compile từng code cell | Đạt |
| Cấu hình 50 epochs trong 6 notebook | Đạt |
| Smoke test trước training dài | Đạt ở code path — bật mặc định, artifact cô lập |
| YOLO/RT-DETR 640 và Faster R-CNN 800/1333 | Đạt |
| Validation-only checkpoint selection | Đạt |
| Resume contract | Đạt |
| DataLoader generator state khi resume | Đạt |
| Multi vehicle–plate association | Đạt ở output contract |
| Test isolation mặc định | Đạt — test evaluation mặc định tắt |
| Dependency online/offline-wheel path | Đạt ở mức code contract |
| Dataset/pretrained/GPU thật trên Kaggle | Không thể xác nhận bằng static review |
| VRAM thực tế của từng batch | Được giảm theo VRAM runtime nhưng vẫn phụ thuộc dữ liệu |

### 15.5. Kết luận vận hành

Sau khi điền các path bắt buộc và attach đúng pretrained artifact, có thể bấm
Run All: preflight và smoke test phải đạt trước khi lượt baseline tối đa 50 epochs
được bắt đầu. Early stopping vẫn có thể kết thúc
sớm hơn 50 nếu validation mAP50 không cải thiện trong số epoch patience đã cấu
hình; đây là hành vi chủ động, không phải lỗi.

Không có static review nào có thể bảo đảm tuyệt đối CUDA kernel, nội dung file
weights hay VRAM trên một Kaggle session chưa chạy. Các rủi ro này giờ được kiểm
tra sớm nhất có thể trước epoch đầu tiên và checkpoint được ghi mỗi epoch để có
thể resume an toàn.

### 15.6. Đánh giá lại bảng vấn đề phần 14

| Hạng mục | Trạng thái hiện hành | Ghi chú |
| --- | --- | --- |
| Split chỉ cân bằng số ảnh | `PARTIALLY SOLVED` | Đã tối ưu size + hai histogram và báo deviation; không thể bảo đảm tỷ lệ tuyệt đối khi similarity group không được phép tách. |
| Không có output vehicle type/multi-association | `SOLVED` ở output contract | Có primary fields và danh sách `associations` cho mọi plate hợp lệ. |
| Resume không lưu patience/RNG/DataLoader state | `SOLVED` cho pipeline hiện tại | Đã lưu counter, global RNG, CUDA RNG, full config và DataLoader generator state. |
| Automated regression tests | `PARTIALLY SOLVED` | Có 10 test; test model thật phụ thuộc môi trường có PyTorch, còn CUDA/Kaggle vẫn cần runtime thật. |
| Chạy end-to-end trên Kaggle | `UNRESOLVED` về bằng chứng runtime | Đã có smoke test tự động cho dataset, weights, forward/backward, inference và checkpoint; vẫn cần một lần Run All trên Kaggle GPU thật để xác nhận kết quả. |
| Kaggle pip khi Internet tắt | `SOLVED` ở code path | Bỏ qua pip nếu version đúng hoặc cài từ `LOCAL_WHEEL_DIR`. |
| Test-set leakage trong tuning | `SOLVED` theo mặc định | `EVALUATE_TEST_AFTER_TRAINING=False`; người dùng phải chủ động bật cho lần đánh giá cuối. |

## 16. Tái kiểm tra khắt khe sau pull `45c7e05`

Ngày tái kiểm tra: 2026-08-27.

Phần này là trạng thái mới nhất và thay thế kết luận readiness ở phần 15. Phạm vi
theo yêu cầu là 7 notebook: notebook split và 6 notebook training. Repo hiện có
thêm `kaggle_dataset_eda.ipynb`; notebook EDA chỉ được xác nhận compile trong test
chung, không được tính vào kết luận chi tiết bên dưới.

### 16.1. Bằng chứng kiểm tra

```text
HEAD: 45c7e05 bugfix: fix bug lan 2
Worktree trước review: sạch

python tests/compile_notebooks.py
  compiled_notebooks=8 failures=0

python -m unittest discover -s tests -v
  Ran 11 tests - OK

python -m compileall -q src tests
  OK

nbformat.validate trên 7 notebook trong phạm vi
  7/7 OK

git diff --check f56d3de..HEAD
  OK
```

Mọi code cell đều compile và không notebook nào lưu execution count/output.
Pyflakes không tìm thấy lỗi trong notebook split. Sáu notebook training còn unused
import/redefinition; bốn notebook CNN/RT-DETR còn cảnh báo undefined
`MAP50DetectionTrainer` trong hàm YOLO không được gọi. Tên này được bảo vệ bằng
kiểm tra `globals()` và không nằm trên code path của model được chọn, nên không phải
lỗi chặn chạy của 6 notebook hiện tại.

Các kiểm tra CPU bổ sung cho code được trích trực tiếp từ notebook:

- letterbox/inverse-letterbox trên ảnh `1920x1080` có sai số round-trip lớn nhất
  khoảng `1.9e-05` pixel;
- association với 2 vehicle, 3 plate trả đúng `car`, `truck`, và `(None, None)`
  cho plate không nằm trong vehicle;
- case AP có 2 prediction và 2 ground truth chồng nhau chỉ đánh dấu
  `tp_at_50=[True, False]`; đây là vấn đề metric được ghi ở NEW-1.

### 16.2. Đối chiếu các vấn đề đã nêu

| Vấn đề ở phần 14–15 | Trạng thái tại `45c7e05` | Kết luận khắt khe |
| --- | --- | --- |
| `requirements.txt` thiếu/mismatch dependency | `SOLVED` | Đã có đúng `PyYAML==6.0.2`, `transformers==4.49.0`, `ultralytics==8.4.115`. |
| Kaggle Internet tắt | `SOLVED` ở code path | Có `LOCAL_WHEEL_DIR`, `--no-index`, `--find-links`; vẫn cần người dùng attach đủ wheel. |
| Test tự động chạy sau training | `SOLVED` theo mặc định | `EVALUATE_TEST_AFTER_TRAINING=False`. |
| Association chỉ trả một plate | `SOLVED` | Trả mọi plate vượt threshold trong `associations`/`license_plates`. |
| Fallback sang vehicle không liên quan | `SOLVED` | Không có vehicle chứa tâm thì trả `vehicle_type=None`, `vehicle_box=None`. |
| Resume chưa khóa config | `SOLVED` | CNN/RT-DETR so sánh full config; YOLO dùng `run_contract.json`. |
| Resume thiếu patience/DataLoader RNG | `SOLVED` ở notebook | Đã lưu/khôi phục `patience_count` và `dataloader_rng_state`. |
| Split chỉ tối ưu số ảnh | `PARTIALLY SOLVED` | Cost đã gồm object/class-image histogram nhưng vẫn là heuristic và có mismatch class hiếm ở NEW-3. |
| AP match ground truth đã dùng | `PARTIALLY SOLVED` | Ba backend nay nhất quán với matcher Ultralytics, nhưng matcher vẫn có case undercount và không phải COCO score-first; xem NEW-1. |
| Plate nhỏ ở input 640 | `PARTIALLY SOLVED` | Có thống kê/cảnh báo, chưa tự chặn hoặc chọn lại resolution. |
| Automated tests | `PARTIALLY SOLVED` | 11 test đều pass nhưng nhiều test notebook vẫn chỉ tìm fragment source. |
| Kaggle smoke/end-to-end thật | `UNRESOLVED` về bằng chứng | Có smoke code nhưng chưa chạy do không có dataset, weights và GPU thật. |

### 16.3. Vấn đề mới phát hiện

#### NEW-1. Matcher AP có thể undercount ground truth chồng nhau — mức cao

`detection_average_precision()` tạo toàn bộ cặp IoU đạt threshold, sort theo IoU,
sau đó unique prediction và unique ground truth. Với hai prediction cùng lớp và
hai ground truth chồng nhau, cả hai prediction có thể ưu tiên cùng ground truth;
ground truth thứ hai vẫn còn match hợp lệ nhưng bị bỏ.

Case CPU đã chạy trực tiếp trên hàm notebook:

```text
GT0 = [0, 0, 10, 10]
GT1 = [1, 0, 11, 10]
P0  = [0, 0, 10, 10], confidence=0.9
P1  = [0, 0, 10, 10], confidence=0.8

Kết quả notebook tại IoU 0.50: [True, False]
Score-first greedy có thể match P0->GT0 và P1->GT1: [True, True]
```

Code notebook khớp matcher native của Ultralytics 8.4.115, nên so sánh ba backend
vẫn nhất quán. Tuy nhiên, không nên mô tả metric này là COCO AP tương đương tuyệt
đối. Chính thảo luận Ultralytics cũng phân biệt IoU-first của Ultralytics và
score-first của COCO. Nếu mục tiêu là COCO parity, cần dùng `pycocotools.COCOeval`
hoặc matcher score-first chung cho cả ba backend.

Tham khảo:

- <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/validator.py>
- <https://github.com/ultralytics/ultralytics/issues/14063>

Trạng thái: `UNRESOLVED`.

#### NEW-2. YOLO smoke test 5% có thể chọn 0 ảnh — mức trung bình

Notebook split chỉ yêu cầu tối thiểu 10 sample. Với khoảng 8 ảnh train,
`round(8 * 0.05) == 0`. Ultralytics 8.4.115 áp dụng fraction bằng:

```python
im_files = im_files[: round(len(im_files) * self.fraction)]
```

Vì vậy `SMOKE_TEST_FRACTION=0.05` có thể làm YOLO smoke test lỗi trên dataset nhỏ,
dù preflight split đã pass. Cần tính fraction từ số ảnh train để giữ ít nhất
`SMOKE_TEST_BATCH_SIZE` ảnh, hoặc tạo file-list smoke rõ ràng.

Tham khảo exact-version source:
<https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.115/ultralytics/data/base.py>

Trạng thái: `UNRESOLVED`.

#### NEW-3. Hợp đồng coverage class giữa split và training chưa thống nhất — mức trung bình

Notebook split chỉ bắt buộc một class có mặt trong cả train/val/test khi class đó
xuất hiện ở ít nhất 3 similarity group. Nếu class chỉ có ở 1–2 group, split vẫn
thành công và đóng gói output. Sau đó cả 6 notebook training lại yêu cầu mọi class
mong đợi có trong cả ba split và dừng bằng `missing_classes`.

Đây là fail-fast hữu ích ở training, nhưng output của notebook split chưa bảo đảm
hợp đồng mà notebook downstream yêu cầu. Split nên dừng và báo thiếu dữ liệu ngay,
hoặc manifest phải đánh dấu dataset không đủ điều kiện cho task 6 nhãn.

Trạng thái: `UNRESOLVED`.

#### NEW-4. Smoke test không có chế độ dừng để người dùng duyệt — mức thấp đến trung bình

`RUN_SMOKE_TEST=True` chạy smoke, rồi nếu pass notebook lập tức bắt đầu lượt train
tối đa 50 epoch trong cùng cell. Không có `SMOKE_TEST_ONLY` hoặc checkpoint thủ công
để người dùng xem `plate_size_stats.json`, VRAM và smoke summary trước khi tiêu tốn
thời gian training dài. Cảnh báo plate nhỏ cũng chỉ `print`, không chặn training.

Trạng thái: `UNRESOLVED` về vận hành; không phải lỗi thuật toán.

#### NEW-5. YOLO smoke subset là prefix theo tên file, không đại diện phân bố — mức thấp

Ultralytics lấy phần đầu danh sách file đã sort khi dùng `fraction`. Smoke test vẫn
phát hiện được nhiều lỗi device/model, nhưng có thể không chạm class hiếm, ảnh cực
dọc/ngang hoặc ảnh có nhiều bbox. Một file-list smoke được chọn theo class và aspect
ratio sẽ có coverage tốt hơn.

Trạng thái: `UNRESOLVED`.

### 16.4. Vấn đề vẫn còn nhưng không phải regression mới

- YOLO và RT-DETR vẫn dùng 640. Bbox không sai, nhưng chất lượng plate nhỏ chỉ có
  thể kết luận sau khi xem `plate_size_stats.json` trên dataset thật.
- Không có dataset/checkpoint/GPU thật trong workspace, nên chưa xác minh CUDA,
  VRAM, local pretrained contents, symlink trên Kaggle Working và artifact reload.
- Split similarity/hash là heuristic; group lớn có thể làm tỷ lệ 80/10/10 lệch.
- Augmentation đang tắt hoàn toàn. Đây không chặn chạy nhưng có thể giảm khả năng
  tổng quát hóa; cần quyết định bằng validation experiment, không thể kết luận tĩnh.
- `make_loaders()` luôn đặt `persistent_workers=True` và `prefetch_factor=2`.
  Cấu hình mặc định `num_workers=8` hợp lệ, nhưng nếu người dùng đổi workers về 0
  để debug Kaggle thì DataLoader sẽ lỗi. Nên condition hai option này theo
  `num_workers > 0`.

### 16.5. Kết luận readiness mới

Không phát hiện SyntaxError, undefined name trên code path được chọn, sai mapping
6/1 nhãn hay sai round-trip bbox. Các bản sửa dependency, test isolation, resume
và multi-association là hợp lệ về mặt tĩnh.

Tuy nhiên, kết luận “có thể bấm Run All để train dài” ở phần 15 là quá mạnh. Trạng
thái khắt khe hiện tại là: **có thể chạy smoke test trên Kaggle, chưa nên tự động
chạy tiếp 50 epoch**. Nên xử lý NEW-1, NEW-2 và NEW-3 trước; tối thiểu bổ sung
`SMOKE_TEST_ONLY=True`, chạy smoke, xem thống kê/VRAM, rồi mới chủ động bật training
dài.

## 17. Tái kiểm tra khắt khe theo chế độ không chạy smoke test

Ngày tái kiểm tra: 2026-08-27.

Phần này là kết luận mới nhất và thay thế kết luận vận hành ở mục 16.5. Phạm vi vẫn
là 7 notebook: `kaggle_split_dataset.ipynb` và 6 notebook training. HEAD vẫn là
`45c7e05`; do code notebook không đổi so với lần kiểm tra ở mục 16, không có vấn đề
cũ nào được xác nhận là đã sửa thêm trong lần này.

### 17.1. Bằng chứng kiểm tra lại

```text
HEAD: 45c7e05 bugfix: fix bug lan 2

python tests/compile_notebooks.py
  compiled_notebooks=8 failures=0

python -m unittest discover -s tests -v
  Ran 11 tests - OK

python -m compileall -q src tests
  OK

nbformat.validate trên 7 notebook trong phạm vi
  validated=7

Đối chiếu cặp notebook vehicle/plate-only theo từng backend
  Mọi code cell sau cell cấu hình giống nhau trong từng cặp

Kiểm tra trực tiếp resize/inverse-resize trên ảnh 1920x1080
  bbox_roundtrip_max_error_px = 3.0517578125e-05

Kiểm tra trực tiếp matcher AP lấy từ notebook
  notebook_tp_at_50 = [True, False]
```

Sáu notebook đều có đúng một cấu hình `epochs=50` và mặc định
`EVALUATE_TEST_AFTER_TRAINING=False`. Không có notebook nào lưu output hoặc
execution count.

### 17.2. Trạng thái tổng hợp mới nhất

| Mức | Vấn đề | Trạng thái | Áp dụng khi không chạy smoke |
| --- | --- | --- | --- |
| Cao | NEW-1: matcher AP trong notebook undercount ở case ground truth chồng nhau | `UNRESOLVED` | Có; ảnh hưởng validation và báo cáo cuối |
| Cao | NEW-6: YOLO `best.pt` không được chọn theo metric notebook công bố | `UNRESOLVED` | Có; ảnh hưởng training chính |
| Trung bình | NEW-3: contract coverage class giữa split và training không thống nhất | `UNRESOLVED` | Có; có thể làm training dừng sau khi split đã thành công |
| Trung bình | NEW-8: test AP hiện tại kiểm tra code trong `src`, không kiểm tra metric đang nằm trong notebook | `UNRESOLVED` | Có; 11 test pass không chứng minh notebook đã hết NEW-1 |
| Trung bình | NEW-2: YOLO smoke fraction 5% có thể chọn 0 ảnh | `UNRESOLVED` trong code | Không, nếu thực sự đặt `RUN_SMOKE_TEST=False` |
| Thấp–trung bình | NEW-4: smoke pass xong tự động train dài | `UNRESOLVED` trong code | Không, nếu thực sự đặt `RUN_SMOKE_TEST=False` |
| Thấp | NEW-5: YOLO smoke lấy prefix file, không đại diện phân bố | `UNRESOLVED` trong code | Không, nếu thực sự đặt `RUN_SMOKE_TEST=False` |
| Thấp–trung bình | `num_workers=0` không tương thích với options DataLoader hiện tại | `UNRESOLVED` có điều kiện | Chỉ xảy ra nếu người dùng đổi workers về 0 |

Các trạng thái vẫn giữ nguyên:

- mapping 6 nhãn cho `vehicle_and_plate` và remap `{5: 0}` cho `plate_only`:
  `SOLVED`;
- dependency pin và đường cài offline wheel: `SOLVED` ở mức code path;
- test-set isolation mặc định: `SOLVED`;
- resume contract, patience và DataLoader RNG: `SOLVED` ở mức notebook;
- trả nhiều plate và không gán fallback vehicle sai: `SOLVED`;
- cân bằng split theo số ảnh/object/class-image: `PARTIALLY SOLVED`;
- plate nhỏ ở input 640: `PARTIALLY SOLVED`, vì mới thống kê/cảnh báo;
- chạy thật trên Kaggle GPU với dataset và pretrained artifact: `UNRESOLVED` về
  bằng chứng runtime.

### 17.3. NEW-6 — YOLO chọn checkpoint theo sai metric đã công bố — mức cao

Hai notebook YOLO khai báo:

```python
CHECKPOINT_SELECTION_METRIC = 'validation_mAP50'
```

Code cũng định nghĩa `MAP50DetectionTrainer`, với `validate()` trả fitness bằng
`metrics/mAP50(B)`. Tuy nhiên trainer này chỉ được truyền vào `run_yolo_smoke_test()`.
Trong `train_yolo_model()`, lời gọi training chính không có đối số
`trainer=MAP50DetectionTrainer`:

```python
result = model.detector.train(
    data=str(dataset_yamls[task]),
    epochs=config['epochs'],
    ...
)
```

Với Ultralytics 8.4.115, fitness mặc định của detection dùng trọng số
`[0, 0, 0, 1]` cho `[precision, recall, mAP50, mAP50-95]`; do đó `best.pt` mặc định
được chọn theo **mAP50-95**, không phải mAP50. Training chính sau đó copy chính file
native `best.pt` này sang checkpoint chuẩn, trong khi metadata vẫn ghi
`validation_mAP50`.

Hệ quả:

- checkpoint YOLO không được chọn cùng tiêu chí với CNN và RT-DETR;
- so sánh ba backend không còn cùng checkpoint-selection contract;
- artifact/metadata mô tả sai cách `best.pt` được chọn;
- tắt smoke test không khắc phục lỗi, vì trainer mAP50 càng không được dùng ở luồng
  training chính.

Cách sửa: truyền `trainer=MAP50DetectionTrainer` vào đúng lời gọi
`train_yolo_model()` và thêm regression test xác nhận lời gọi training chính dùng
trainer này. Sau sửa cần kiểm tra resume trên một run YOLO thật.

Nguồn exact-version:

- <https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.115/ultralytics/utils/metrics.py>
- <https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.115/ultralytics/engine/trainer.py>

Trạng thái: `UNRESOLVED`.

### 17.4. NEW-8 — unit test AP không bao phủ implementation trong notebook — mức trung bình

Test `test_ap_matches_an_available_ground_truth` đã pass vì nó gọi
`src.experiments.metrics._class_ap`. Sáu notebook training lại chứa một bản
`detection_average_precision()` riêng và bản này vẫn trả `[True, False]` cho đúng
case chồng lấn mà test trong `src` kỳ vọng recall bằng 1.0.

Vì vậy kết quả `Ran 11 tests - OK` không phủ định NEW-1. Nên trích metric dùng chung
từ một module duy nhất, hoặc thêm test thực thi trực tiếp hàm được lấy từ notebook.

Trạng thái: `UNRESOLVED`.

### 17.5. Kết luận về resize và readiness

Resize không làm lệch bbox theo phép biến đổi hiện tại:

- Faster R-CNN nhận ảnh/bbox theo cùng hệ tọa độ và resize nội bộ;
- RT-DETR dùng letterbox, biến đổi bbox bằng `scale_x/scale_y` cùng offset, rồi đảo
  phép biến đổi khi evaluation;
- YOLO dùng bbox YOLO normalized và pipeline native;
- round-trip trực tiếp trên ảnh khác tỷ lệ có sai số chỉ khoảng `3.1e-05` pixel.

Điểm còn lại của input 640 là mất chi tiết đối với plate rất nhỏ, không phải sai tọa
độ bbox.

Với chế độ không chạy smoke, code có thể đi thẳng vào training sau preflight nhưng
không còn phép thử forward/backward/inference ngắn để phát hiện sớm lỗi dataset,
checkpoint, CUDA hoặc VRAM. **Chưa nên dùng kết quả để so sánh ba model** trước khi
sửa NEW-6 và NEW-1. NEW-3 cũng cần được xử lý ở notebook split để output split luôn
đáp ứng contract mà cả 6 notebook training yêu cầu.

### 17.6. Trạng thái sau khi xử lý các lỗi phần 17

Ngày cập nhật: 2026-08-27.

| Vấn đề | Trạng thái code hiện tại | Thay đổi |
| --- | --- | --- |
| NEW-1: matcher AP undercount ground truth chồng nhau | `SOLVED` ở implementation | Cả 6 notebook dùng score-first greedy matching: prediction được xét theo confidence giảm dần và chỉ match ground truth chưa dùng. |
| NEW-6: YOLO chọn checkpoint sai metric | `SOLVED` ở code path | Cả smoke và training chính truyền `trainer=MAP50DetectionTrainer`; `best.pt` và early stopping dùng validation mAP50. |
| NEW-3: split/training coverage contract không thống nhất | `SOLVED` bằng fail-fast | Notebook split yêu cầu mỗi class có ít nhất 3 similarity group độc lập trước khi chia và vẫn kiểm tra class xuất hiện trong cả ba split. |
| NEW-8: test không chạy matcher notebook | `SOLVED` ở test contract | Regression test trích và thực thi trực tiếp `score_first_correct_matrix()` từ từng notebook trên case 2 prediction/2 ground truth chồng nhau. Test tự skip nếu interpreter không có NumPy/PyTorch/torchvision. |
| NEW-2: smoke fraction có thể chọn 0 ảnh | `SOLVED` | Không còn truyền `fraction` cho Ultralytics. Notebook tạo dataset smoke riêng, luôn chọn ít nhất batch size hoặc toàn bộ split nếu nhỏ hơn. |
| NEW-5: smoke lấy prefix không đại diện | `SOLVED` ở heuristic | Subset smoke chọn ảnh phủ từng class, aspect ratio nhỏ/lớn, ảnh nhiều bbox và phần còn lại bằng shuffle seed cố định. |
| NEW-4: smoke pass rồi tự train 50 epochs | `SOLVED` bằng chế độ cấu hình | Có `SMOKE_TEST_ONLY`; mặc định hiện là `False` để Run All tiếp tục training theo yêu cầu vận hành mới. Đặt `True` khi cần dừng sau smoke để duyệt thủ công. |
| `num_workers=0` lỗi DataLoader options | `SOLVED` | `persistent_workers` và `prefetch_factor` chỉ được thêm khi `workers > 0`. |

Các trạng thái trên là kết luận từ code và regression contract. CUDA, nội dung pretrained
artifact, VRAM và resume YOLO vẫn cần một lần chạy Kaggle thật. Khi chuẩn bị chạy đủ 50
epochs, có thể giữ `RUN_SMOKE_TEST=True` và `SMOKE_TEST_ONLY=False` để smoke pass rồi tiếp tục
training. Đặt `SMOKE_TEST_ONLY=True` nếu muốn tách bước duyệt thủ công.

Kiểm tra local sau sửa bằng môi trường có NumPy/PyTorch/torchvision:

```text
tests/compile_notebooks.py
  compiled_notebooks=8 failures=0

python -m unittest discover -s tests -p test_*.py -v
  Ran 12 tests - OK (không skip)

python -m compileall -q src tests
  OK
```

## 18. Contract hiện hành sau khi xác nhận label nguồn là YOLO

Ngày cập nhật: 2026-08-31.

Label nguồn và label trong split đều dùng YOLO normalized:

```text
class_id x_center y_center width height
```

Pipeline hiện hành:

- split validate YOLO, bỏ từng dòng lỗi nhưng giữ ảnh, và ghi lại YOLO không đổi;
- plate dHash chuyển `xc,yc,width,height` sang `xyxy` chỉ để crop ảnh;
- EDA tính bbox edges, width, height và area từ YOLO đúng semantics;
- staging của hai task chỉ lọc/remap class, không chuyển `xyxy` sang YOLO;
- Faster R-CNN adapter đổi YOLO normalized sang absolute pixel `xyxy`;
- RT-DETR adapter đổi sang COCO absolute pixel `x,y,width,height`; image processor
  resize ảnh gốc về 640x640 trong cả train và exported inference;
- YOLO đọc label YOLO trực tiếp và dùng native letterbox 640x640;
- staging cache có schema version để không tái sử dụng output theo contract cũ.

Các checkpoint hiện có metadata source `xyxy` là artifact theo contract cũ và không
được dùng để resume hoặc so sánh với run mới. Phải tạo split/output directory mới,
chạy EDA, smoke test, rồi mới train 50 epochs.

### 17.7. Sửa luồng continue/resume của YOLO

Hai notebook YOLO dùng `SMOKE_TEST_ONLY=False` mặc định, vì vậy smoke pass sẽ đi tiếp vào
training. Từ khóa Python `continue` chỉ còn chạy khi người dùng chủ động đặt
`SMOKE_TEST_ONLY=True`; khi đó nó có nghĩa là bỏ qua training chính, không phải resume.

Resume training dùng checkpoint cụ thể thay vì boolean chung:

- ưu tiên `native/weights/last.pt` nếu `AUTO_RESUME=True` và file tồn tại;
- nếu không có, có thể đặt `YOLO_RESUME_CHECKPOINT` tới một `last.pt` đã upload;
- truyền `resume=str(resume_checkpoint)` và khóa `save_dir` về native run hiện tại;
- từ chối `best.pt` inference-only hoặc checkpoint đã bị strip optimizer;
- `MAP50DetectionTrainer.check_resume()` giữ `TRAINING_CONFIG['yolo']['epochs']` làm tổng
  số epoch mục tiêu, khắc phục hành vi Ultralytics 8.4.115 khôi phục và ưu tiên giá trị
  epoch cũ trong checkpoint.

Ví dụ: checkpoint dừng sau epoch 12 và cấu hình `epochs=50` sẽ tiếp tục từ epoch 13 đến
tổng cộng 50 epoch; nó không chạy thêm 50 epoch.

### 17.8. Contract output Kaggle

Mọi thư mục output được yêu cầu nằm dưới `/kaggle/working` để Kaggle persist khi lưu
version. Mỗi notebook giữ đồng thời thư mục kết quả và một ZIP nằm ngoài thư mục đó,
do đó ZIP không tự chứa chính nó:

- split: `PREPARED_ROOT/` và `/kaggle/working/license_plate_split.zip`;
- EDA: `EDA_OUTPUT_ROOT/` và `/kaggle/working/dataset_eda_reports.zip`;
- training: `OUTPUT_ROOT/` và `OUTPUT_ROOT.parent / (OUTPUT_ROOT.name + '.zip')`.

Folder training chứa trực tiếp `best.pt`, `evaluation_metrics.json`,
`model_metadata.json`, `summary.json`, test predictions nếu được bật, và `hf_model/` đối
với RT-DETR. ZIP được tạo atomically từ đúng nội dung folder bằng đường dẫn tương đối và
cell cuối hiển thị `FileLink` để tải.
