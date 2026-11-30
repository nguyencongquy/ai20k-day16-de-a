# AI20K Day 16 · Đề A

## Vấn đề và nghiên cứu

Với ngân sách kiểm tra 20 ảnh, **xếp hạng theo bất đồng giữa ảnh nguyên và ảnh cắt có tìm được nhiều ảnh chứa người nhỏ bị bỏ sót hơn lấy mẫu ngẫu nhiên không?**

**Giả thuyết.** Khi cùng detector đưa ảnh nguyên và vùng cắt về kích thước đầu vào 320 × 320, một người nhỏ có thể chiếm nhiều pixel đầu vào hơn trong vùng cắt. Một dự đoán mới ở vùng cắt là tín hiệu để ưu tiên kiểm tra ảnh. Nghiên cứu SAHI giải thích cơ chế này và thử trên dữ liệu ảnh nhìn từ trên cao. PoC dùng ý tưởng cắt ảnh và đo tỷ lệ tìm trúng ca lỗi trên COCO. [Akyon, Altinuc và Temizel, ICIP 2022](https://arxiv.org/abs/2202.06934)

## Dữ liệu và quyền sử dụng

- COCO 2017 validation có nhãn hộp giới hạn `person`. Dùng 140 ảnh, gồm 30 ảnh dev để kiểm tra riêng và 110 ảnh pool để so sánh hai cách chọn. Lấy ngẫu nhiên theo seed 16 từ các ảnh có ID giấy phép trỏ đến CC BY 2.0 và URL Flickr trong metadata. Chọn từ toàn bộ loại cảnh đủ điều kiện, kể cả ảnh không có người. [Tải COCO](https://cocodataset.org/#download)
- Lọc trùng theo SHA-256 và loại ảnh có dHash cách tối đa 4 bit so với một ảnh đã giữ, rồi mới chia tập. Manifest giữ ID gốc, URL Flickr, SHA-256, vai trò và nguồn quyền từng ảnh. COCO val2017 không cung cấp ID cảnh gốc cho cách lấy mẫu này, nên cột `group_id` ghi `unknown`. Đơn vị đánh giá là ảnh. [COCO 2017](https://cocodataset.org/#detection-eval)
- Quyền ảnh dùng cho phân tích nội bộ được đối chiếu theo metadata COCO và CC BY 2.0. Ảnh gốc lấy từ kho COCO và chỉ lưu trong bộ nhớ đệm cục bộ. Cột `share_allowed=review` ghi phần kiểm tra còn lại ở nguồn Flickr trước khi tái phân phối ảnh. Nhãn COCO Consortium theo CC BY 4.0. [Điều khoản COCO](https://cocodataset.org/dataset/termsofuse.htm) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Mô hình là Torchvision SSDlite320 MobileNet V3 Large, weights `COCO_V1`, dùng cho suy luận CPU trong lab. Mã Torchvision có giấy phép BSD-3-Clause. Tài liệu Torchvision lưu ý trọng số có thể chịu điều khoản riêng hoặc điều khoản từ bộ dữ liệu huấn luyện. Gói PoC tải trọng số trực tiếp từ Torchvision khi chạy. [SSDLite320](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) · [Điều khoản sử dụng mô hình](https://github.com/pytorch/vision/blob/main/docs/source/models.rst) · [Giấy phép mã Torchvision](https://github.com/pytorch/vision/blob/main/LICENSE)

## Cài đặt và chạy lại

Chạy từ thư mục chứa README bằng Python 3.11. Cần Internet ở lần đầu để cài thư viện và tải dữ liệu, trọng số. Mã tải riêng tệp nhãn validation (~19 MB), đối chiếu SHA-256 với bản gốc, rồi tải ảnh mẫu. Tham số cố định ở đầu `prepare.py` và `experiment.py`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py --data ./cache
python experiment.py rank --data ./cache
python experiment.py verify --data ./cache
```

`rank` đọc ảnh và manifest, ghi `evidence/locked_selection.json`. `verify` mới dùng hộp nhãn COCO để kiểm chứng danh sách đã khóa. Có thể demo lại bước `verify` từ cache đã chạy. Mở `cache/local_preview.html` để trình bày câu hỏi của đề, lý do cắt ảnh và lần lượt xem ảnh xe buýt gốc, bốn vùng cắt, dự đoán dùng để chọn ảnh và nhãn COCO xác nhận lỗi. Cuối ví dụ là bảng kết quả 20 ảnh mỗi cách.

## Đối chứng và quy tắc kiểm chứng

1. **Ngẫu nhiên.** Lấy 20 ID không lặp từ pool, seed 16.
2. **Bất đồng ảnh nguyên và ảnh cắt.** Dùng SSDlite trên ảnh nguyên và bốn vùng góc có kích thước 62,5% mỗi chiều, tương đương chồng lấn 20% chiều của vùng giữa hai vùng kề nhau. Ánh xạ hộp về ảnh gốc, giữ lớp `person` với điểm ≥ 0,20 ở ảnh cắt, gộp hộp ảnh cắt bằng NMS với IoU 0,50. Giữ tín hiệu có hộp cao dưới 32 px và IoU < 0,50 với mọi hộp `person` ảnh nguyên có điểm ≥ 0,30. Điểm mỗi ảnh là điểm cao nhất trong các tín hiệu, hoặc 0. Sắp giảm dần, hòa điểm theo thứ tự ngẫu nhiên seed 16, lấy 20 ảnh.
3. **Kiểm chứng.** Bỏ nhãn nhóm người `iscrowd`. Ghép từng dự đoán `person` ảnh nguyên có điểm ≥ 0,30, theo thứ tự điểm giảm dần, với hộp người thật chưa ghép có IoU cao nhất và ≥ 0,50. Ảnh chứa lỗi mục tiêu nếu có ít nhất một hộp thật cao dưới 32 px chưa được ghép. Ngưỡng tính bằng pixel ảnh gốc, dùng làm định nghĩa cho PoC. Báo số ảnh chứa lỗi chia 20 cho mỗi phương pháp. Ảnh xuất hiện ở cả hai danh sách được kiểm một lần và tính vào từng danh sách.

## Kết quả

| Cách chọn | Ảnh có lỗi / ảnh kiểm | Precision@20 |
| --- | ---: | ---: |
| Ngẫu nhiên, seed 16 | 2/20 | 10% |
| Bất đồng ảnh nguyên và ảnh cắt | 8/20 | 40% |

Chênh **+30 điểm phần trăm**, tương ứng thêm 6 ảnh có lỗi với cùng ngân sách 20 ảnh. Hai danh sách chia sẻ 12 ảnh, nên có 28 ảnh duy nhất đã kiểm trong hai top 20.

Sau khi khóa danh sách, đối chiếu cho thấy dev có 5/30 ảnh chứa lỗi, pool có 13/110. Chỉ 9/110 ảnh pool có tín hiệu từ vùng cắt. Trong top 20 đề xuất, 6/9 ảnh có tín hiệu và 2/11 ảnh hòa điểm 0 chứa lỗi mục tiêu.

Xem [danh sách đã kiểm](evidence/selected.csv), [tổng hợp](evidence/results.json) và [ba ca minh họa](evidence/cases.html). Môi trường đã chạy là macOS ARM64, Python 3.11.15, Torch 2.7.1, Torchvision 0.22.1, CPU.

## Phân tích lỗi và bước tiếp theo

| ID COCO | Quan sát |
| --- | --- |
| 176037 | Ảnh phố ban đêm có hai người nhỏ ở bên phải mà SSDlite ảnh nguyên bỏ qua. Phương pháp chọn đúng ảnh, dù hộp tín hiệu có điểm cao nhất ở phía trái và độ chồng tốt nhất giữa tín hiệu và hai hộp lỗi chỉ khoảng 0,18. |
| 465675 | Ảnh thuyền và xe kéo được chọn với điểm 0,352. Vùng cắt tạo tín hiệu quanh thuyền và ở mép phải. Nhãn COCO không có hộp người nhỏ đủ điều kiện, nên ảnh được tính là chọn nhầm. |
| 217400 | Hai hộp người nhỏ nằm ở vùng cửa sổ tàu. Cả ảnh nguyên và vùng cắt đều không tạo tín hiệu đạt ngưỡng. Ảnh nhận điểm 0 và nằm ngoài top 20 đề xuất. |

**Giới hạn.** Kết quả đo trên một mẫu COCO, một seed và một cấu hình detector. Ngưỡng 32 px phụ thuộc kích thước ảnh. Nhãn COCO có thể thiếu người rất nhỏ, và dHash chỉ giúp phát hiện một số ảnh gần trùng. Phép đo đánh giá khả năng ưu tiên ảnh cho người kiểm duyệt. Đánh giá tác động lên recall sau huấn luyện sẽ cần một thử nghiệm và tập kiểm tra độc lập.

**Bước tiếp theo.** Kiểm bằng mắt thêm các vùng điểm cao bị lệch hộp và các ca rất nhỏ qua kính. Chạy thêm nhiều seed đã định trước, sau đó kiểm tra cùng quy trình trên tập camera giao thông có quyền sử dụng và ID cảnh.

## Phân công và demo

**Mã nhóm `2A202603149`**, dùng MSSV của trưởng nhóm.

| Thành viên | MSSV | Phần phụ trách | Phần trình bày khi demo |
| --- | --- | --- | --- |
| Nguyễn Công Quý · Trưởng nhóm | 2A202603149 | Quản lý mã nhóm và `submission.json`. Chốt câu hỏi, giả thuyết và quy tắc xác định ca bỏ sót. Tổng hợp báo cáo và kiểm tra gói nộp. | Giải thích vì sao hai cách chọn được so sánh trên cùng kho và cùng ngân sách 20 ảnh. |
| Trần Đình Quang Vinh | 2A202603041 | Phụ trách dữ liệu COCO và `prepare.py`. Rà nguồn, giấy phép, lọc ảnh gần trùng, chia 30 dev / 110 pool và kiểm tra `data_manifest.csv`. | Chỉ cách truy từ ID ảnh về nguồn và giải thích quy tắc chia tập. |
| Đinh Quốc Tiến | 2A202603028 | Phụ trách nghiên cứu SAHI và bước `rank` trong `experiment.py`. Rà cách chạy SSDlite trên ảnh nguyên và bốn vùng cắt, tính điểm bất đồng, chọn ngẫu nhiên và khóa hai danh sách. | Giải thích vì sao cắt ảnh có thể làm người nhỏ dễ phát hiện hơn và cách xử lý ảnh hòa điểm 0. |
| Trần Phạm Hoàng Phong | 2A202603198 | Phụ trách bước `verify`. Đối chiếu nhãn bằng IoU, kiểm tra Precision@20 và chuẩn bị ba ca minh họa, gồm ca tìm đúng, chọn nhầm và bỏ qua. | Chạy lại `verify`, giải thích kết quả 8/20 so với 2/20 và trình bày một ca sai từ `evidence/cases.html`. |

Các mục trên là phân công. Khi hoàn thành, mỗi thành viên ghi ngắn phần mình đã thực hiện để trưởng nhóm cập nhật báo cáo.
