# einsum-lab — Generalized einsum schedules, exact rational census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*einsum++: An Optimizing Generalized Einsum Compiler* (Risi Kondor;
arXiv:2612.36277, nộp 22/12/2026). **Chỉ đọc abstract** — lab này không
tái lập compiler C++/CUDA, cơ chế JIT từ PyTorch hay hiệu năng phần
cứng của tác giả; mọi định nghĩa dưới đây là của lab.

## Mô hình

Một biểu thức gồm các operand tensor đặc trên trục có tên, giá trị
`Fraction` exact, cộng trục đầu ra. Nhãn chỉ xuất hiện trong operand
thì bị cộng dồn; nhãn lặp trong một operand là đường chéo. Lịch trình
được xét:

- **naive**: một vòng lặp lồng nhau hợp nhất (fused) trên mọi nhãn —
  oracle giá trị, chi phí = tích mọi kích thước nhãn.
- **pairwise**: cây contraction nhị phân, trung gian được vật chất hoá
  (materialize); thứ tự fold trái, greedy theo chi phí bước
  (`greedy step`) hoặc kích thước trung gian (`greedy inter`), và cây
  tối ưu bằng DP tập con. Nhãn riêng của một operand được tiền-rút-gọn
  với chi phí bằng số phần tử của operand (không tính bước này, DP sẽ
  không bao giờ thu phí nhãn riêng — lỗi lab đã bắt và sửa).
- **Convolution 1-D**: direct (fused), im2col (vật chất hoá ma trận
  patch), Toeplitz (vật chất hoá ma trận dải đặc).
- **Sparse gather**: dense, gather-then-contract (vật chất hoá khối đã
  gom), fused sparse (duyệt danh sách chỉ số trực tiếp).
- **Clebsch–Gordan đồ chơi**: tensor coupling `C[m1,m2,M]` với luật
  chọn `M = m1+m2`, tam giác `|l1−l2| ≤ L ≤ l1+l2`, chẵn lẻ khớp;
  contraction dense so với duyệt danh sách nonzero.

Chi phí là số nguyên exact: MAC (nhân–cộng), lần ghi bộ nhớ (phần tử
trung gian vật chất hoá) và lần đọc. Mọi lịch trình kiểm chứng giá trị
bằng oracle naive với dung sai 0. Thư viện chuẩn thuần.

## Phát hiện chính (benchmark 8 bảng, <1 giây)

- **Thứ tự viết sẵn là một lịch trình tệ**: census 400 biểu thức ngẫu
  nhiên (3–5 operand), thứ tự như viết thua cây tối ưu ở **301/400**
  ca, trung vị đắt gấp **1,30 lần**, p90 gấp 4,39, tệ nhất **53,6
  lần**. Chuỗi ma trận (50,5,100,10): viết sẵn 75.000 MAC, tối ưu
  7.500, tệ nhất 500.000 — cùng một biểu thức, chênh **67 lần** chỉ vì
  thứ tự; vòng lặp naive là 250.000.
- **Greedy nhìn trung gian thắng greedy nhìn bước**: greedy-step thua
  tối ưu 209/400 (trung vị 1,012, tệ nhất 5,67 lần), greedy-inter chỉ
  thua **83/400** (trung vị đúng 1,000, p90 1,054, tệ nhất 3,32 lần).
  Tối thiểu hoá chi phí bước hiện tại là cái bẫy; tối thiểu hoá thứ
  mình để lại cho bước sau mới là tín hiệu đúng.
- **Fold trái không bao giờ là toàn bộ không gian**: cây tối ưu thắng
  mọi thứ tự fold ở **44/400** ca census (tệ nhất fold gấp 1,33 lần
  cây). Chuỗi (8,64,8,64,8): fold tốt nhất 12.288 MAC, cây cân bằng
  8.704 — compiler chỉ hoán vị thứ tự đã bỏ mất 29% ngay cả khi chọn
  hoán vị hoàn hảo.
- **Fusion thắng vật chất hoá ở ghi, không ở MAC**: im2col và direct
  có MAC bằng nhau tuyệt đối mọi kernel, nhưng im2col ghi
  **2,95–24,75 lần** số phần tử đầu vào (kernel 3→33, n=128) vì các
  patch chồng lấp sao chép lại đầu vào. Toeplitz đặc còn tệ hơn cả hai
  phía: kernel 3 tốn MAC gấp **42,7 lần** direct vì nhân với số 0
  ngoài dải. Điểm cứu im2col là khấu hao: ghi/MAC = 1/số filter đúng
  tuyệt đối (1,0 ở 1 filter → 0,0156 ở 64 filter) — vật chất hoá chỉ
  đáng khi có đủ người tiêu thụ dùng lại.
- **Gather vật chất hoá không bao giờ thắng fused trong mô hình này**:
  MAC bằng nhau, nhưng gather ghi thêm đúng số phần tử đã gom; ở
  mật độ đầy (nnz = số cột) gather đắt gấp đôi dense về tổng thao tác
  (MAC + ghi) trong khi fused chỉ bằng dense. Lợi thế sparse chỉ thật
  khi không vật chất hoá kết quả gom.
- **Coupling Clebsch–Gordan thưa dần theo l**: mật độ nonzero
  22,2% (l=1) → 3,87% (l=8) → **1,02% (l=32)**, hệ số tăng tốc sparse
  4,5× → 25,8× → **97,9×**. Đây là trường hợp generalized einsum thắng
  rõ nhất: cấu trúc chọn lọc mà einsum đặc không biểu diễn được chiếm
  gần như toàn bộ chi phí ở l lớn.
- **Không gian tìm kiếm bùng nổ**: 10 operand có 3,6 triệu thứ tự fold
  và **17,6 tỷ** cây contraction có nhãn — liệt kê toàn bộ là không
  thể, nên compiler buộc phải kết hợp heuristic tốt (greedy-inter) với
  tìm kiếm cục bộ/DP tập con, và giá trị của việc sinh nhiều biến thể
  rồi đo trên phần cứng đích nằm ở chỗ heuristic nào cũng thua tối ưu
  ở một phần tư số ca trở lên.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 -m benchmarks.bench             # 8 bảng
```

## English summary

Toy exact-rational census of generalized-einsum schedules, inspired
only by the abstract of arXiv:2612.36277 (einsum++). Written operand
order loses to the optimal contraction tree in 301/400 random
expressions (median 1.30x, worst 53.6x MACs); greedy-by-intermediate
size beats greedy-by-step-cost (83 vs 209 losses); optimal trees beat
every left-fold order in 44/400 cases. im2col matches direct
convolution in MACs but writes 2.95–24.75x the input, amortizing as
exactly 1/filters; materialized gather never beats fused sparse;
Clebsch–Gordan-like coupling density falls to 1.02% at l=32 (97.9x
sparse speedup). Standard library only; all values checked exactly
against a naive fused-loop oracle.
