# Báo cáo đánh giá ba mô hình object detection

## 1. Phạm vi và nguồn số liệu

Báo cáo tổng hợp 6 thí nghiệm tương ứng với 3 mô hình:

- Faster R-CNN ResNet-50 FPN v2 (`cnn`);
- YOLO26n (`yolo`);
- RT-DETRv2 ResNet-50 (`transformer`);

Ứng với từng mô hình, nhóm thực hiện so sánh hiệu quả của 3 mô hình trên 2 task: 
- Task 1: `vehicle_and_plate`, phát hiện 5 loại xe và biển số;
- Task 2: `plate_only`, chỉ phát hiện biển số.

Nguồn số liệu:

- `models/detr/1/summary.json` và `models/detr/6/summary.json`;
- `models/yolo/1/summary.json` và `models/yolo/6/summary.json`;
- `models/rcnn/1/summary.json` và `models/rcnn/6/summary.json`;

Tất cả metric theo ngưỡng confidence 0.25 và IoU 0.50, trừ AP được báo cáo
riêng tại IoU 0.50, IoU 0.75 và trung bình 0.50:0.95. `accuracy` trong artifact
được định nghĩa là `TP / (TP + FP + FN)`, tức detection accuracy/Jaccard trên
tập prediction–target, không phải classification accuracy thông thường.

### Giới hạn quan trọng

Chỉ hai artifact Faster R-CNN có `test_metrics`. Bốn artifact RT-DETRv2 và YOLO
đều chứa `test_metrics: {}`. Vì vậy:

- có thể so sánh cả ba mô hình trên validation;
- chỉ có thể phân tích khả năng tổng quát hóa validation → test của Faster R-CNN;
- chưa thể tuyên bố RT-DETRv2 hoặc YOLO tốt hơn Faster R-CNN trên test.

Ngoài ra, thư mục `data` cục bộ hiện có 92 ảnh test thiếu label và 91 label test
bị trùng từ validation. Các kết quả đã lưu có số target riêng (ví dụ 939 biển số
trên test), nên không được xem là kết quả tái lập trên trạng thái `data` cục bộ
hiện tại cho đến khi split này được sửa.

## 2. Task 1 — phát hiện loại xe và biển số

### 2.1. Kết quả validation

| Mô hình | IoU | Precision | Recall | F1 | Accuracy | mAP50 | mAP75 | mAP50–95 | Vehicle macro AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 0.8197 | 0.6487 | 0.4184 | **0.5087** | **0.3411** | **0.2782** | 0.1350 | 0.1490 | **0.1894** |
| RT-DETRv2 | 0.8054 | 0.3656 | **0.4704** | 0.4114 | 0.2590 | 0.2773 | 0.1628 | **0.1696** | 0.1891 |
| YOLO26n | **0.8801** | **0.8012** | 0.3451 | 0.4824 | 0.3178 | 0.2467 | **0.1702** | 0.1642 | 0.1458 |

Faster R-CNN có mAP50 cao nhất nhưng chỉ hơn RT-DETRv2 khoảng 0.0009, một khác
biệt quá nhỏ để coi là ưu thế thực tế nếu chưa chạy lặp nhiều seed. Faster R-CNN
cũng có F1 và accuracy cao nhất, cho thấy cân bằng precision–recall tốt nhất tại
confidence 0.25.

RT-DETRv2 có recall cao nhất và mAP50–95 cao nhất. Kết quả này cho thấy mô hình
phát hiện được nhiều đối tượng hơn và giữ chất lượng tốt hơn khi yêu cầu IoU tăng,
dù precision tại threshold cố định thấp do tạo nhiều false positive.

YOLO26n có precision và IoU của các cặp match cao nhất, nhưng recall thấp. Nói
cách khác, các box mà YOLO giữ lại thường chính xác, nhưng mô hình bỏ sót nhiều
đối tượng. IoU cao không bù được false negative nên mAP50 và vehicle macro AP50
thấp hơn hai mô hình còn lại.

### 2.2. AP50 validation theo class

| Class | Faster R-CNN | RT-DETRv2 | YOLO26n | Tốt nhất |
| --- | ---: | ---: | ---: | --- |
| motorcycle | 0.3076 | 0.2576 | **0.3651** | YOLO26n |
| car | 0.1691 | **0.2048** | 0.1657 | RT-DETRv2 |
| truck | 0.1391 | **0.1724** | 0.1096 | RT-DETRv2 |
| bus | 0.1559 | **0.1973** | 0.0085 | RT-DETRv2 |
| van | **0.1755** | 0.1137 | 0.0803 | Faster R-CNN |
| license_plate_2line | 0.7218 | 0.7182 | **0.7510** | YOLO26n |

RT-DETRv2 tốt nhất ở `car`, `truck` và `bus`; Faster R-CNN tốt nhất ở `van`;
YOLO tốt nhất ở `motorcycle` và biển số. Tuy nhiên YOLO gần như không học được
`bus`: AP50 chỉ 0.0085, đồng thời precision/recall tại threshold 0.25 đều bằng 0
cho `bus` và `van`. Đây là điểm yếu nghiêm trọng nếu Task 1 yêu cầu đủ 5 loại xe.

Số target validation rất mất cân bằng: motorcycle 942, car 553, truck 94, van
71 và bus chỉ 29. Vì vậy metric của class hiếm, đặc biệt bus, có phương sai cao;
không nên kết luận từ một lần train duy nhất.

### 2.3. Kết quả test hiện có: Faster R-CNN

| Metric | Validation | Test | Thay đổi test − validation |
| --- | ---: | ---: | ---: |
| IoU | 0.8197 | 0.8193 | -0.0003 |
| Precision | 0.6487 | 0.6202 | -0.0285 |
| Recall | 0.4184 | 0.4025 | -0.0159 |
| F1 | 0.5087 | 0.4881 | -0.0206 |
| Accuracy | 0.3411 | 0.3229 | -0.0182 |
| mAP50 | 0.2782 | 0.2092 | -0.0690 |
| mAP75 | 0.1350 | 0.1226 | -0.0124 |
| mAP50–95 | 0.1490 | 0.1260 | -0.0230 |
| Vehicle macro AP50 | 0.1894 | 0.1087 | -0.0807 |

mAP50 giảm khoảng 24.8% tương đối và vehicle macro AP50 giảm khoảng 42.6%.
Trong khi đó AP50 biển số chỉ giảm từ 0.7218 xuống 0.7114. Suy giảm tổng thể vì
khả năng phân loại/phát hiện xe không tổng quát tốt, đặc biệt các class hiếm:

- motorcycle: 0.3076 → 0.2506;
- car: 0.1691 → 0.1302;
- truck: 0.1391 → 0.0706;
- bus: 0.1559 → 0.0475;
- van: 0.1755 → 0.0448.

Task 1 của Faster R-CNN vì vậy đã học biển số khá ổn định nhưng chưa học đủ tốt
các loại xe hiếm. Cần ưu tiên kiểm tra phân phối class, thêm dữ liệu thật cho
truck/bus/van và chạy nhiều seed trước khi tinh chỉnh threshold.

## 3. Task 2 — chỉ phát hiện biển số

### 3.1. Kết quả validation

| Mô hình | IoU | Precision | Recall | F1 | Accuracy | mAP50 | mAP75 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 0.8979 | 0.7295 | 0.7295 | 0.7295 | 0.5742 | 0.7477 | 0.6675 | 0.5972 |
| RT-DETRv2 | **0.9319** | **0.7948** | **0.7888** | **0.7918** | **0.6553** | **0.8028** | **0.7526** | **0.7229** |
| YOLO26n | 0.9193 | 0.7765 | 0.7414 | 0.7585 | 0.6110 | 0.7583 | 0.7187 | 0.6469 |

RT-DETRv2 đứng đầu toàn bộ metric validation của Task 2. So với YOLO, RT-DETRv2
hơn khoảng 0.0445 mAP50 và 0.0760 mAP50–95. So với Faster R-CNN, chênh lệch lần
lượt khoảng 0.0551 và 0.1257. Đây là ứng viên tốt nhất cho plate-only theo
validation hiện có, nhưng vẫn cần test metrics trước khi chốt.

### 3.2. Kết quả test hiện có: Faster R-CNN

| Metric | Validation | Test | Thay đổi test − validation |
| --- | ---: | ---: | ---: |
| IoU | 0.8979 | 0.8892 | -0.0087 |
| Precision | 0.7295 | 0.7533 | +0.0237 |
| Recall | 0.7295 | 0.7348 | +0.0053 |
| F1 | 0.7295 | 0.7439 | +0.0144 |
| Accuracy | 0.5742 | 0.5923 | +0.0181 |
| mAP50 | 0.7477 | 0.7421 | -0.0056 |
| mAP75 | 0.6675 | 0.6513 | -0.0162 |
| mAP50–95 | 0.5972 | 0.5874 | -0.0099 |

Task plate-only của Faster R-CNN tổng quát hóa ổn định: mAP50 chỉ giảm khoảng
0.7% tương đối, trong khi precision, recall và F1 tại threshold 0.25 còn tăng nhẹ.
Sự giảm mAP75/mAP50–95 cho thấy độ khít box trên test kém hơn một chút, nhưng
không có dấu hiệu overfit nghiêm trọng như Task 1.

## 4. Hiệu năng tính toán được ghi nhận

| Mô hình/task | Thời gian train | Latency validation (ms/ảnh) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: |
| Faster R-CNN — vehicle_and_plate | 4.85 giờ | 17.61 | 14,760.8 |
| RT-DETRv2 — vehicle_and_plate | 1.03 giờ | **3.87** | **1,865.3** |
| YOLO26n — vehicle_and_plate | **7.12 phút** | 6.32 | 3,073.3 |
| Faster R-CNN — plate_only | 2.78 giờ | 15.03 | 14,760.4 |
| RT-DETRv2 — plate_only | 1.01 giờ | **3.85** | **1,863.0** |
| YOLO26n — plate_only | **6.45 phút** | 6.33 | 3,073.3 |

YOLO có thời gian huấn luyện ngắn nhất. RT-DETRv2 lại có latency và VRAM được
báo cáo thấp nhất, còn Faster R-CNN chậm và tốn bộ nhớ nhất. Các con số này chỉ
nên so sánh trực tiếp nếu sáu run dùng cùng GPU, batch/inference protocol và trạng
thái warm-up. Artifact không lưu đủ thông tin để xác nhận hoàn toàn điều đó.

`best_epoch` của hai YOLO summary là `-1`, nên không thể phân tích tốc độ hội tụ
theo epoch của YOLO từ artifact hiện tại.

## 5. So sánh và kết luận

### Task 1: vehicle_and_plate

- RT-DETRv2 là lựa chọn cân bằng tốt theo AP: mAP50 gần như ngang Faster R-CNN,
  mAP50–95 cao nhất, recall cao nhất và tốt nhất trên 3/5 class xe.
- Faster R-CNN có F1/accuracy validation cao nhất và phân bố class cân bằng hơn
  YOLO, nhưng test cho thấy vehicle macro AP50 giảm mạnh và chi phí tính toán cao.
- YOLO phù hợp khi ưu tiên thời gian train, precision và phát hiện biển số, nhưng
  chưa phù hợp để làm model Task 1 cuối cùng vì bỏ sót nhiều đối tượng và gần như
  thất bại ở bus/van.

Kết luận tạm thời: ưu tiên RT-DETRv2 cho vòng đánh giá Task 1 tiếp theo, nhưng chưa
thể chọn model cuối cùng trước khi chạy test cho RT-DETRv2 và YOLO trên cùng split.

### Task 2: plate_only

- RT-DETRv2 dẫn đầu rõ ràng trên toàn bộ validation metrics.
- YOLO đứng thứ hai và có lợi thế huấn luyện nhanh.
- Faster R-CNN thấp nhất trên validation nhưng là model duy nhất đã chứng minh độ
  ổn định trên test.

Kết luận tạm thời: RT-DETRv2 là ứng viên chính cho Task 2; Faster R-CNN là baseline
test đáng tin cậy; YOLO là lựa chọn nhẹ khi thời gian huấn luyện quan trọng. Thứ
hạng cuối cùng vẫn phải chờ test metrics của RT-DETRv2 và YOLO.

## 6. Việc cần làm để hoàn tất so sánh

1. Sửa split test cục bộ để mọi image stem có đúng label stem và không trùng val.
2. Khóa checkpoint đã chọn bằng validation mAP50, không tune thêm trên test.
3. Chạy test đúng một lần cho bốn artifact RT-DETRv2/YOLO còn thiếu.
4. Xác nhận cả sáu model dùng cùng confidence, IoU matcher, inverse-resize và test
   manifest.
5. Cập nhật báo cáo bằng test mAP50, mAP75, mAP50–95, per-class AP, latency và VRAM
   của đủ sáu thí nghiệm.
