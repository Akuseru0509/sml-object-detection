# Báo cáo test metrics của các mô hình

Quy ước: các giá trị `<...>` là placeholder cần thay bằng số liệu trong
`test_metrics` sau khi chạy đánh giá tập test.

Nhóm thực hiện thí nghiệm trên 3 mô hình khác nhau là:
- Faster-RCNN (`cnn`)
- Yolo26n (`YOLO`)
- RT-DETRv2 (`transformers`)

Ứng với từng mô hình, nhóm sẽ thực hiện 2 thí nghiệm, bao gồm:
- Task 1: Phát hiện loại xe và biển số (`vehicle_and_plate`)
- Task 2: Chỉ phát hiện biển số (`plate_only`)

Mục đích của thí nghiệm là để đánh giá ảnh hưởng của việc xác định phương tiện đến khả năng phát hiện biển số xe của mô hình. 

## Task 1 — vehicle_and_plate

### Test metrics tổng hợp

| Mô hình | IoU | Precision | Recall | F1 | Accuracy | mAP50 | mAP75 | mAP50–95 | Vehicle macro AP50 | Plate recall | Latency (ms/ảnh) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 0.8193 | 0.6202 | 0.4025 | 0.4881 | 0.3229 | 0.2092 | 0.1226 | 0.1260 | 0.1087 | 0.7050 | 15.9201 | 14,760.8 |
| RT-DETRv2 | `<RTDETR_TASK1_TEST_IOU>` | `<RTDETR_TASK1_TEST_PRECISION>` | `<RTDETR_TASK1_TEST_RECALL>` | `<RTDETR_TASK1_TEST_F1>` | `<RTDETR_TASK1_TEST_ACCURACY>` | `<RTDETR_TASK1_TEST_MAP50>` | `<RTDETR_TASK1_TEST_MAP75>` | `<RTDETR_TASK1_TEST_MAP50_95>` | `<RTDETR_TASK1_TEST_VEHICLE_MACRO_AP50>` | `<RTDETR_TASK1_TEST_PLATE_RECALL>` | `<RTDETR_TASK1_TEST_LATENCY_MS>` | `<RTDETR_TASK1_TEST_PEAK_VRAM_MIB>` |
| YOLO26n | `<YOLO_TASK1_TEST_IOU>` | `<YOLO_TASK1_TEST_PRECISION>` | `<YOLO_TASK1_TEST_RECALL>` | `<YOLO_TASK1_TEST_F1>` | `<YOLO_TASK1_TEST_ACCURACY>` | `<YOLO_TASK1_TEST_MAP50>` | `<YOLO_TASK1_TEST_MAP75>` | `<YOLO_TASK1_TEST_MAP50_95>` | `<YOLO_TASK1_TEST_VEHICLE_MACRO_AP50>` | `<YOLO_TASK1_TEST_PLATE_RECALL>` | `<YOLO_TASK1_TEST_LATENCY_MS>` | `<YOLO_TASK1_TEST_PEAK_VRAM_MIB>` |

### Test AP theo class

| Mô hình | Class | Targets | AP50 | AP75 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Faster R-CNN | motorcycle | 918 | 0.2506 | 0.0586 | 0.0966 |
| Faster R-CNN | car | 545 | 0.1302 | 0.0375 | 0.0562 |
| Faster R-CNN | truck | 96 | 0.0706 | 0.0015 | 0.0197 |
| Faster R-CNN | bus | 29 | 0.0475 | 0.0217 | 0.0230 |
| Faster R-CNN | van | 57 | 0.0448 | 0.0093 | 0.0187 |
| Faster R-CNN | license_plate_2line | 939 | 0.7114 | 0.6069 | 0.5416 |
| RT-DETRv2 | motorcycle | `<RTDETR_TASK1_TEST_MOTORCYCLE_TARGETS>` | `<RTDETR_TASK1_TEST_MOTORCYCLE_AP50>` | `<RTDETR_TASK1_TEST_MOTORCYCLE_AP75>` | `<RTDETR_TASK1_TEST_MOTORCYCLE_MAP50_95>` |
| RT-DETRv2 | car | `<RTDETR_TASK1_TEST_CAR_TARGETS>` | `<RTDETR_TASK1_TEST_CAR_AP50>` | `<RTDETR_TASK1_TEST_CAR_AP75>` | `<RTDETR_TASK1_TEST_CAR_MAP50_95>` |
| RT-DETRv2 | truck | `<RTDETR_TASK1_TEST_TRUCK_TARGETS>` | `<RTDETR_TASK1_TEST_TRUCK_AP50>` | `<RTDETR_TASK1_TEST_TRUCK_AP75>` | `<RTDETR_TASK1_TEST_TRUCK_MAP50_95>` |
| RT-DETRv2 | bus | `<RTDETR_TASK1_TEST_BUS_TARGETS>` | `<RTDETR_TASK1_TEST_BUS_AP50>` | `<RTDETR_TASK1_TEST_BUS_AP75>` | `<RTDETR_TASK1_TEST_BUS_MAP50_95>` |
| RT-DETRv2 | van | `<RTDETR_TASK1_TEST_VAN_TARGETS>` | `<RTDETR_TASK1_TEST_VAN_AP50>` | `<RTDETR_TASK1_TEST_VAN_AP75>` | `<RTDETR_TASK1_TEST_VAN_MAP50_95>` |
| RT-DETRv2 | license_plate_2line | `<RTDETR_TASK1_TEST_PLATE_TARGETS>` | `<RTDETR_TASK1_TEST_PLATE_AP50>` | `<RTDETR_TASK1_TEST_PLATE_AP75>` | `<RTDETR_TASK1_TEST_PLATE_MAP50_95>` |
| YOLO26n | motorcycle | `<YOLO_TASK1_TEST_MOTORCYCLE_TARGETS>` | `<YOLO_TASK1_TEST_MOTORCYCLE_AP50>` | `<YOLO_TASK1_TEST_MOTORCYCLE_AP75>` | `<YOLO_TASK1_TEST_MOTORCYCLE_MAP50_95>` |
| YOLO26n | car | `<YOLO_TASK1_TEST_CAR_TARGETS>` | `<YOLO_TASK1_TEST_CAR_AP50>` | `<YOLO_TASK1_TEST_CAR_AP75>` | `<YOLO_TASK1_TEST_CAR_MAP50_95>` |
| YOLO26n | truck | `<YOLO_TASK1_TEST_TRUCK_TARGETS>` | `<YOLO_TASK1_TEST_TRUCK_AP50>` | `<YOLO_TASK1_TEST_TRUCK_AP75>` | `<YOLO_TASK1_TEST_TRUCK_MAP50_95>` |
| YOLO26n | bus | `<YOLO_TASK1_TEST_BUS_TARGETS>` | `<YOLO_TASK1_TEST_BUS_AP50>` | `<YOLO_TASK1_TEST_BUS_AP75>` | `<YOLO_TASK1_TEST_BUS_MAP50_95>` |
| YOLO26n | van | `<YOLO_TASK1_TEST_VAN_TARGETS>` | `<YOLO_TASK1_TEST_VAN_AP50>` | `<YOLO_TASK1_TEST_VAN_AP75>` | `<YOLO_TASK1_TEST_VAN_MAP50_95>` |
| YOLO26n | license_plate_2line | `<YOLO_TASK1_TEST_PLATE_TARGETS>` | `<YOLO_TASK1_TEST_PLATE_AP50>` | `<YOLO_TASK1_TEST_PLATE_AP75>` | `<YOLO_TASK1_TEST_PLATE_MAP50_95>` |

## Task 2 — plate_only

### Test metrics tổng hợp

| Mô hình | IoU | Precision | Recall | F1 | Accuracy | mAP50 | mAP75 | mAP50–95 | Plate recall | Latency (ms/ảnh) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Faster R-CNN | 0.8892 | 0.7533 | 0.7348 | 0.7439 | 0.5923 | 0.7421 | 0.6513 | 0.5874 | 0.7348 | 14.9865 | 14,760.4 |
| RT-DETRv2 | `<RTDETR_TASK2_TEST_IOU>` | `<RTDETR_TASK2_TEST_PRECISION>` | `<RTDETR_TASK2_TEST_RECALL>` | `<RTDETR_TASK2_TEST_F1>` | `<RTDETR_TASK2_TEST_ACCURACY>` | `<RTDETR_TASK2_TEST_MAP50>` | `<RTDETR_TASK2_TEST_MAP75>` | `<RTDETR_TASK2_TEST_MAP50_95>` | `<RTDETR_TASK2_TEST_PLATE_RECALL>` | `<RTDETR_TASK2_TEST_LATENCY_MS>` | `<RTDETR_TASK2_TEST_PEAK_VRAM_MIB>` |
| YOLO26n | `<YOLO_TASK2_TEST_IOU>` | `<YOLO_TASK2_TEST_PRECISION>` | `<YOLO_TASK2_TEST_RECALL>` | `<YOLO_TASK2_TEST_F1>` | `<YOLO_TASK2_TEST_ACCURACY>` | `<YOLO_TASK2_TEST_MAP50>` | `<YOLO_TASK2_TEST_MAP75>` | `<YOLO_TASK2_TEST_MAP50_95>` | `<YOLO_TASK2_TEST_PLATE_RECALL>` | `<YOLO_TASK2_TEST_LATENCY_MS>` | `<YOLO_TASK2_TEST_PEAK_VRAM_MIB>` |

### Test AP của license plate

| Mô hình | Targets | AP50 | AP75 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Faster R-CNN | 939 | 0.7421 | 0.6513 | 0.5874 |
| RT-DETRv2 | `<RTDETR_TASK2_TEST_PLATE_TARGETS>` | `<RTDETR_TASK2_TEST_PLATE_AP50>` | `<RTDETR_TASK2_TEST_PLATE_AP75>` | `<RTDETR_TASK2_TEST_PLATE_MAP50_95>` |
| YOLO26n | `<YOLO_TASK2_TEST_PLATE_TARGETS>` | `<YOLO_TASK2_TEST_PLATE_AP50>` | `<YOLO_TASK2_TEST_PLATE_AP75>` | `<YOLO_TASK2_TEST_PLATE_MAP50_95>` |
