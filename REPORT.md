# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `Các thử nghiệm đều giữ cố định `real: 1` (30 ảnh thật), `iterations: 400`, `imgsz: 480`, `freeze: 10`, không lọc điều kiện thời tiết/ban đêm và không dùng `synth.exclude`:

- **thu1** (trộn 200 ảnh synth): Giả thuyết là thêm dữ liệu mô phỏng giúp tăng độ đa dạng. Kết quả AP50 thật tăng từ 54.9 lên 58.8, nhưng tỷ lệ synth quá lớn so với 30 ảnh thật dễ làm lệch phân phối. Quyết định: giảm số ảnh synth ở lượt sau.
- **thu2** (giảm xuống 100 ảnh synth): Giả thuyết là giảm tỷ lệ synth giúp mô hình không bị quá khớp vào miền mô phỏng. Kết quả AP50 thật tăng lên 61.1 (person tăng từ 51.5 lên 59.5). Quyết định: giữ 100 ảnh synth và thử augmentation đơn giản.
- **thu3** (100 ảnh synth + `fliplr: 0.5`): Giả thuyết là lật ngang giúp mô hình tổng quát hóa hướng xuất hiện của xe và người. Kết quả AP50 thật đạt 59.1 (thấp hơn nhẹ so với `thu2`). Quyết định: kết hợp thêm augmentation nâng cao để tăng đa dạng bối cảnh.
- **thu4** (100 ảnh synth + `fliplr: 0.5` + `mosaic: 0.5`): Giả thuyết là ghép ảnh mosaic giúp phát hiện tốt hơn các vật thể nhỏ và nhiều bối cảnh. Kết quả AP50 thật đạt cao nhất 66.3 (`car` 70.2, `person` 62.4). Các ảnh batch và dự đoán sau train cho thấy box khớp sát hơn và giảm bỏ sót.` ở chỗ cần điền.

Mã số: 2A202603058
Link fork GitHub: https://github.com/vanahtran/K5-L2L3-Lab-Day18-TranAnhVan-2A202603058-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Dữ liệu gồm 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic để chọn trộn và 24 ảnh test synthetic để đo domain gap. Hai XML được người học rà nhãn và xuất từ công cụ offline. Lệnh labels ghi nhận tập test có 111 car và 37 person: giữ nguyên 135 box, chỉnh 4, thêm 9, xóa 4. Tập train có 143 car và 15 person: giữ nguyên 149 box, chỉnh 3, thêm 6, xóa 25. Các ảnh r012.jpg và r028.jpg thuộc nhóm có thay đổi trong tập test; r045.jpg và r069.jpg thuộc nhóm có thay đổi trong tập train. Nhãn đã được xuất sang datasets/test_real và datasets/real_train; ảnh test không được dùng để train. Phân loại nguyên nhân sửa nhãn và trường hợp khó cần đối chiếu trực tiếp hình ảnh, không suy ra chỉ từ số box thay đổi.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.9 | 61.8 | 48.0 | 80.5 |
| synth_only | 31.2 | 36.9 | 25.6 | 95.5 |

Khi chỉ train trên ảnh mô phỏng (`synth_only`), mô hình đạt AP50 rất cao trên tập synth (95.5) nhưng giảm mạnh xuống 31.2 trên ảnh thật (chênh lệch 64.3 điểm AP50). Nguyên nhân là sự khác biệt về ánh sáng, độ tương phản, kết cấu bề mặt và bối cảnh thực tế phức tạp hơn so với môi trường giả lập, khiến mô hình bỏ sót nhiều đối tượng nhỏ hoặc bị che khuất trên ảnh thật (như trong các ảnh kiểm tra ở `results/synth_only_misses.jpg`).

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Các thử nghiệm đều giữ cố định `real: 1` (30 ảnh thật), `iterations: 400`, `imgsz: 480`, `freeze: 10`, không lọc điều kiện thời tiết/ban đêm và không dùng `synth.exclude`:

- **thu1** (trộn 200 ảnh synth): Giả thuyết là thêm dữ liệu mô phỏng giúp tăng độ đa dạng. Kết quả AP50 thật tăng từ 54.9 lên 58.8, nhưng tỷ lệ synth quá lớn so với 30 ảnh thật dễ làm lệch phân phối. Quyết định: giảm số ảnh synth ở lượt sau.
- **thu2** (giảm xuống 100 ảnh synth): Giả thuyết là giảm tỷ lệ synth giúp mô hình không bị quá khớp vào miền mô phỏng. Kết quả AP50 thật tăng lên 61.1 (person tăng từ 51.5 lên 59.5). Quyết định: giữ 100 ảnh synth và thử augmentation đơn giản.
- **thu3** (100 ảnh synth + `fliplr: 0.5`): Giả thuyết là lật ngang giúp mô hình tổng quát hóa hướng xuất hiện của xe và người. Kết quả AP50 thật đạt 59.1 (thấp hơn nhẹ so với `thu2`). Quyết định: kết hợp thêm augmentation nâng cao để tăng đa dạng bối cảnh.
- **thu4** (100 ảnh synth + `fliplr: 0.5` + `mosaic: 0.5`): Giả thuyết là ghép ảnh mosaic giúp phát hiện tốt hơn các vật thể nhỏ và nhiều bối cảnh. Kết quả AP50 thật đạt cao nhất 66.3 (`car` 70.2, `person` 62.4). Các ảnh batch và dự đoán sau train cho thấy box khớp sát hơn và giảm bỏ sót.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.9 | 61.8 | 48.0 | 52.0 | 75.5 | 80.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.2 | 36.9 | 25.6 | 23.6 | 83.3 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 66.3 | 70.2 | 62.4 | 54.1 | 80.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.1 | 62.7 | 59.5 | 52.7 | 78.8 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 59.1 | 64.7 | 53.5 | 53.4 | 79.0 | 97.6 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 58.8 | 66.1 | 51.5 | 50.7 | 84.3 | 99.7 |

Cấu hình được chọn là **thu4** (`real: 1`, `synth.count: 100`, `fliplr: 0.5`, `mosaic: 0.5`), đạt AP50 thật **66.3**, tăng **+11.4** điểm AP50 so với `real_only` (54.9). Việc chỉ chọn cấu hình tốt nhất trên cùng 24 ảnh thật có giới hạn là dễ bị quá khớp (overfitting) vào tập kiểm tra nhỏ này, nên chênh lệch vài điểm có thể chịu ảnh hưởng của cách lấy mẫu và không đảm bảo giữ nguyên hiệu quả trên tập ảnh thật lớn hơn ngoài thực tế.
