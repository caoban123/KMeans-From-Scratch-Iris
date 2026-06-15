# MTH00056 - Phương pháp toán cho AI | Lab 3: K-Means Clustering

Dự án này là bài tập thực hành số 3 (Lab 3) môn **Phương pháp toán cho AI (Mathematical Methods for AI)**, tập trung vào việc tự triển khai thuật toán gom cụm K-Means từ cơ bản đến nâng cao (vector hóa tính toán bằng NumPy) và áp dụng trên bộ dữ liệu Iris.

---

## 📌 Tổng quan dự án

Mục tiêu chính của bài thực hành bao gồm:
1. **Lý thuyết**: Trả lời các câu hỏi nền tảng về học không giám sát (Unsupervised Learning), hàm mất mát WCSS (Within-Cluster Sum of Squares), các bước Expectation (E-step) và Maximization (M-step), cũng như cơ sở toán học của phương pháp khuỷu tay (Elbow Method).
2. **Cài đặt K-Means từ đầu (Scratch)**: Xây dựng lớp `KmeansRandom` bằng NumPy mà không sử dụng các thư viện học máy có sẵn như Scikit-learn.
3. **Tối ưu hóa khoảng cách**: Vector hóa các phép tính khoảng cách Euclidean giữa vector-ma trận và ma trận-ma trận bằng NumPy broadcasting để tăng tốc hiệu năng.
4. **Đánh giá và Trực quan hóa**: Thử nghiệm trên tập dữ liệu Iris, ánh xạ nhãn để tính toán độ chính xác phân cụm (~88.67%) và vẽ biểu đồ phân cụm 2D.
5. **Mở rộng (Elbow Method)**: Triển khai phương pháp Elbow để tìm số lượng cụm $K$ tối ưu.

---

## 📂 Cấu trúc thư mục

```text
├── MTH00056_Lab3.pdf   # Đề bài chi tiết của Lab 3
├── Iris.csv            # Bộ dữ liệu hoa Iris nổi tiếng (150 mẫu, 4 đặc trưng, 3 lớp)
├── 24122029.ipynb      # Jupyter Notebook chứa toàn bộ bài làm lý thuyết và thực hành
└── test.py             # File test thử nghiệm và tối ưu hóa tính toán khoảng cách nhanh
```

---

## 🛠️ Công nghệ sử dụng

- **Python 3.x**
- **NumPy**: Xử lý tính toán đại số tuyến tính và vector hóa.
- **Pandas**: Đọc và xử lý tập dữ liệu csv.
- **Matplotlib**: Trực quan hóa dữ liệu và biểu đồ phân cụm, biểu đồ khuỷu tay.

---

## 💡 Các điểm nhấn kỹ thuật

### 1. Vector hóa tính toán khoảng cách (`test.py`)
Thay vì sử dụng các vòng lặp `for` lồng nhau chậm chạp để tính khoảng cách giữa các điểm, dự án áp dụng công thức khai triển bình phương khoảng cách Euclidean:
$$d(z, x)^2 = \|z - x\|^2 = \|z\|^2 + \|x\|^2 - 2 \langle z, x \rangle$$

Đoạn code trong `test.py` biểu diễn việc tối ưu hóa tính khoảng cách ma trận-ma trận cực nhanh bằng NumPy broadcasting:
```python
def kc2_fast(z, X):
    # z: ma trận kích thước (M, D)
    # X: ma trận kích thước (N, D)
    return np.sum(z * z, axis=1)[:, np.newaxis] + np.sum(X * X, axis=1) - 2 * z.dot(X.T)
```

### 2. Triển khai K-Means
- **Khởi tạo**: Chọn ngẫu nhiên $K$ điểm dữ liệu làm tâm cụm ban đầu.
- **Vòng lặp E-step & M-step**: Lặp cho đến khi vị trí các centroid hội tụ (sự thay đổi nhỏ hơn `threshold=1e-4`) hoặc đạt số vòng lặp tối đa.
- **Ánh xạ nhãn**: Vì K-Means gom cụm không có nhãn, thuật toán tự tìm hoán vị tốt nhất của các nhãn dự đoán để đối chiếu với nhãn thực tế nhằm tính toán độ chính xác khách quan nhất.

---

## 📈 Kết quả thực nghiệm

- **Độ chính xác gom cụm trên Iris dataset**: Đạt **88.67%** (khớp nhãn tối ưu).
- **Phương pháp Elbow**: Đồ thị WCSS cho thấy đường cong gãy khúc rõ rệt tại $K = 3$, trùng khớp hoàn toàn với số lớp thực tế trong tập dữ liệu.

---

## 🚀 Hướng dẫn chạy chương trình

1. Cài đặt các thư viện cần thiết:
   ```bash
   pip install numpy pandas matplotlib notebook
   ```
2. Chạy file kiểm thử khoảng cách:
   ```bash
   python test.py
   ```
3. Mở Jupyter Notebook để xem chi tiết bài giải lý thuyết và thực hành:
   ```bash
   jupyter notebook 24122029.ipynb
   ```
