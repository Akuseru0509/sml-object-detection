# Object Detection Application

Ứng dụng phát hiện phương tiện và biển số xe từ ảnh tĩnh cho môn Học Thống Kê. Hệ thống sử dụng RT-DETRv2 làm mô hình chính để phát hiện 6 lớp đối tượng: `motorcycle`, `car`, `truck`, `bus`, `van`, `license_plate_2line`. OCR biển số ưu tiên Gemini API và fallback sang VietOCR khi cần.

## Thành viên

| MSSV | Họ tên |
| --- | --- |
| 23127069 | Nguyễn Minh Khôi |
| 23127084 | Dương Thành Lộc |
| 23127250 | Trần Hồng Phương |

## Mục tiêu

- Phát hiện biển số xe 2 dòng.
- Phát hiện đồng thời phương tiện và biển số xe.
- Hiển thị bounding box, class, confidence, OCR biển số, số lượng phương tiện theo lớp và thời gian suy luận.

## Dữ liệu và mô hình

Dataset gồm 2.171 ảnh và 7.041 bounding box, chia thành train/validation/test theo tỷ lệ khoảng 70/15/15. Annotation gốc dùng tọa độ pixel tuyệt đối dạng `class_id x_min y_min x_max y_max`.

Nhóm thử nghiệm Faster R-CNN, RT-DETRv2 và YOLO. Theo báo cáo, RT-DETRv2 đạt kết quả tốt nhất trên cả hai task, với mAP@50-95 cao nhất và hiệu năng suy luận tốt trong thiết lập thực nghiệm. Vì vậy ứng dụng hiện tại chỉ sử dụng model:

```text
models/detr/6/best.pt
models/detr/6/hf_model/
```

## Cấu trúc chính

```text
src/web/backend/                         FastAPI backend
vehicle-&-license-plate-detection-ui/    React/Vite frontend
models/detr/6/                           RT-DETRv2 checkpoint
models/ocr/vietocr/                      VietOCR fallback weights
config/                                  Cấu hình huấn luyện/OCR
report.pdf                               Báo cáo đồ án
```

## Cài đặt

Tạo và kích hoạt virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Tạo file `.env` ở root project hoặc trong folder UI:

```env
GEMINI='your-api-key'
```

Cài frontend:

```powershell
cd "vehicle-&-license-plate-detection-ui"
npm install
```

## Chạy ứng dụng

Chạy backend từ root project:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.web.backend.main:app --host 0.0.0.0 --port 8000
```

Chạy frontend:

```powershell
cd "vehicle-&-license-plate-detection-ui"
npm run dev
```

Mở trình duyệt tại:

```text
http://localhost:3000
```

## Kiểm tra nhanh

```powershell
.\.venv\Scripts\python.exe -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/api/health').read().decode())"
```

Kết quả mong đợi:

```json
{
  "ok": true,
  "model": "detr",
  "ocr": "gemini"
}
```

Nếu không có Gemini key hoặc Gemini lỗi, backend vẫn chạy detection và fallback OCR bằng VietOCR.
