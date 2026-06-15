# MTH00056 - Phương pháp toán cho AI | Lab 3: K-Means Clustering

Dự án này là bài tập thực hành số 3 (Lab 3) môn **Phương pháp toán cho AI (Mathematical Methods for AI)**. Nội dung chính tập trung vào việc nghiên cứu lý thuyết, tự cài đặt thuật toán gom cụm **K-Means** từ cơ bản đến nâng cao (vector hóa phép toán bằng NumPy) và áp dụng trên bộ dữ liệu Iris nổi tiếng.

---

## 📌 Tổng quan dự án

Mục tiêu chính của bài thực hành bao gồm:
1. **Nghiên cứu lý thuyết**: Trả lời các câu hỏi nền tảng về học không giám sát (Unsupervised Learning), phân tích hàm mất mát WCSS (Within-Cluster Sum of Squares) và cơ sở toán học đứng sau thuật toán K-Means dưới góc nhìn của thuật toán tối ưu hóa Expectation-Maximization (EM).
2. **Cài đặt K-Means từ đầu (Scratch)**: Xây dựng lớp `KmeansRandom` bằng NumPy mà không sử dụng các thư viện học máy có sẵn như Scikit-learn để hiểu rõ luồng hoạt động của thuật toán.
3. **Tối ưu hóa tính toán (Vectorization)**: So sánh hiệu năng và cài đặt các hàm tính toán khoảng cách Euclidean nhanh bằng kỹ thuật NumPy broadcasting và cấu trúc vector hóa.
4. **Đánh giá & Trực quan hóa**: Thử nghiệm phân cụm trên tập dữ liệu Iris, thực hiện ánh xạ nhãn dự đoán để tính toán độ chính xác phân cụm đạt được (~88.67%) và vẽ biểu đồ phân cụm 2D trực quan.
5. **Mở rộng (Elbow Method)**: Triển khai phương pháp Elbow để tìm số lượng cụm $K$ tối ưu một cách khách quan dựa trên đồ thị WCSS.

---

## 📂 Cấu trúc thư mục

```text
├── MTH00056_Lab3.pdf   # Đề bài chi tiết của Lab 3
├── Iris.csv            # Bộ dữ liệu hoa Iris (150 mẫu, 4 đặc trưng, 3 lớp thực tế)
├── 24122029.ipynb      # Jupyter Notebook chứa toàn bộ bài làm lý thuyết và thực hành
├── test.py             # Script kiểm thử và tối ưu hóa tính toán khoảng cách nhanh bằng NumPy
├── kmeans_clusters.png # Ảnh biểu đồ phân cụm K-Means (K=3) được trích xuất
├── elbow_method.png    # Ảnh đồ thị Elbow tìm K tối ưu được trích xuất
└── README.md           # Hướng dẫn chi tiết dự án
```

---

## 📝 Chi tiết phần lý thuyết

### Câu 1: Phát biểu bài toán Học không giám sát (Unsupervised Learning) và vị trí của K-Means
- **Học không giám sát**: Cho tập dữ liệu huấn luyện $\mathcal{D} = \{x^{(1)}, x^{(2)}, \ldots, x^{(n)}\}$ không đi kèm nhãn mục tiêu $y$. Mục tiêu là tự động khám phá cấu trúc ẩn (hidden structures), các quy luật phân bố hoặc mối tương quan tự nhiên bên trong dữ liệu.
- **K-Means thuộc học không giám sát vì**:
  - Không yêu cầu nhãn lớp để hướng dẫn quá trình huấn luyện.
  - Phân tách dữ liệu hoàn toàn dựa trên các thuộc tính khoảng cách hình học (Euclidean distance) giữa các điểm dữ liệu.
  - Tự động gán các điểm có tính chất tương đồng vào cùng một cụm.

### Câu 2: Mục tiêu cốt lõi của K-Means và Hàm mất mát WCSS
Mục tiêu cốt lõi là phân hoạch $N$ điểm dữ liệu thành $K$ cụm $\{S_1, S_2, \ldots, S_K\}$ sao cho tổng bình phương khoảng cách nội cụm (Within-Cluster Sum of Squares - WCSS) đạt giá trị nhỏ nhất:
$$L(S, \mu) = \sum_{j=1}^{K} \sum_{x_i \in S_j} \|x_i - \mu_j\|^2$$
Trong đó $\mu_j$ là tâm (centroid) của cụm $S_j$.
- **Tương đương tối thiểu hóa phương sai nội cụm**: Việc cực tiểu hóa tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm của nó thực chất chính là việc làm giảm độ phân tán (phương sai) nội bộ của từng cụm dữ liệu, giúp các cụm thu được có độ nén (cohesion) cao nhất.

### Câu 3: Thuật toán K-Means dưới dạng mã giả & Liên hệ thuật toán EM
```text
Input: Tập dữ liệu D, Số lượng cụm K, Số lần lặp tối đa max_iter
Output: Tập hợp các tâm cụm μ và các cụm dữ liệu C

1. Khởi tạo: Chọn ngẫu nhiên K điểm từ D làm các tâm cụm ban đầu: μ₁, μ₂, ..., μₖ
2. Lặp cho đến khi hội tụ (tâm cụm không đổi hoặc đạt max_iter):
   a. Bước gán cụm (E-step):
      Với mỗi điểm x_i thuộc D:
         Gán x_i vào cụm C_j sao cho khoảng cách ||x_i - μ_j||² là nhỏ nhất.
   b. Bước cập nhật tâm (M-step):
      Với mỗi cụm C_j:
         Cập nhật μ_j = (1 / |C_j|) * Σ x_i (với mọi x_i thuộc C_j)
3. Trả về kết quả các cụm C và các tâm μ
```
- **Expectation Step (E-step)**: Bước gán cụm. Tại đây ta ước lượng biến ẩn chỉ định cụm (cluster assignment) cho từng điểm dữ liệu dựa trên các giá trị tâm cụm hiện tại.
- **Maximization Step (M-step)**: Bước cập nhật tâm cụm. Ta tối ưu hóa hàm mục tiêu WCSS bằng cách tính toán lại các giá trị tâm cụm mới (trung bình cộng hình học) để cực đại hóa độ tương đồng nội cụm.

### Câu 4: Cơ sở toán học của Phương pháp Elbow (Khuỷu tay)
Khi số lượng cụm $K$ tăng lên, giá trị WCSS chắc chắn sẽ giảm dần (vì các cụm nhỏ hơn thì khoảng cách tới tâm cụm sẽ ngắn lại). Tuy nhiên, nếu tăng $K$ quá mức cần thiết, mô hình sẽ bị quá khớp (overfitting).
- **Ý tưởng**: Chọn giá trị $K^*$ tại điểm mà đồ thị WCSS(K) xuất hiện một nếp gấp khúc mạnh nhất (giống như khuỷu tay). Sau điểm này, việc tăng $K$ không còn làm giảm đáng kể WCSS nữa, biểu thị rằng cấu trúc cụm tự nhiên đã được phát hiện đầy đủ.

---

## 🛠️ Chi tiết phần thực hành cài đặt

### 1. Vector hóa khoảng cách (`test.py`)
Để tránh sử dụng vòng lặp `for` lồng nhau gây chậm trễ hiệu năng khi tính khoảng cách ma trận-ma trận lớn, dự án đã triển khai và so sánh:
- **`kc2(z, X)`**: Sử dụng vòng lặp duyệt từng dòng (chậm).
- **`kc2_fast(z, X)`**: Sử dụng kỹ thuật broadcasting của NumPy dựa trên khai triển biểu thức đại số tuyến tính:
  ```python
  def kc2_fast(z, X):
      return np.sum(z * z, axis=1)[:, np.newaxis] + np.sum(X * X, axis=1) - 2 * z.dot(X.T)
  ```
  Phép toán này cho tốc độ thực thi nhanh hơn hàng chục lần so với vòng lặp thông thường.

### 2. Tiền xử lý dữ liệu Iris
- Đọc file `Iris.csv` bằng thư viện Pandas.
- Loại bỏ cột `Id` không mang thông tin phân cụm.
- Tách các cột đặc trưng (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`) chuyển thành mảng NumPy `X`.
- Mã hóa cột nhãn thực tế `Species` (`Iris-setosa` $\rightarrow$ 0, `Iris-versicolor` $\rightarrow$ 1, `Iris-virginica` $\rightarrow$ 2) chuyển thành mảng `y` phục vụ cho việc đánh giá độ chính xác sau khi gom cụm.

### 3. Xây dựng lớp `KmeansRandom`
Lớp đối tượng được thiết kế chuẩn hướng đối tượng với các phương thức chính:
- **`fit(X)`**: Huấn luyện mô hình, tự động dừng lặp khi khoảng cách di chuyển của các tâm cụm nhỏ hơn $10^{-4}$.
- **`predict(x)`**: Dự đoán cụm của điểm dữ liệu mới dựa trên tâm cụm gần nhất.
- **`compute_loss(X)`**: Tính toán giá trị WCSS hiện tại của toàn bộ tập dữ liệu.

---

## 📊 Kết quả thực nghiệm và Trực quan hóa

### 1. Độ chính xác phân cụm
Mô hình `KmeansRandom` sau khi gom cụm được đánh giá chéo với nhãn thực tế thông qua một thuật toán khớp nhãn tối ưu (`align_labels`). Độ chính xác phân cụm thực tế đạt được là:
$$\text{Accuracy} = \mathbf{88.67\%}$$
Đây là kết quả rất tốt đối với một thuật toán học không giám sát đơn giản trên tập dữ liệu Iris, khi hai loài Versicolor và Virginica có một vùng giao thoa đặc trưng khá lớn về mặt phân bố.

### 2. Trực quan hóa cụm (K = 3)
Dưới đây là biểu đồ phân cụm dữ liệu Iris trên không gian 2D của hai thuộc tính **Petal Length** và **Petal Width** cùng các trọng tâm cụm (kí hiệu chữ **X** đen):

![Biểu đồ phân cụm K-Means](kmeans_clusters.png)

### 3. Đồ thị Elbow Method tìm K tối ưu
Thử nghiệm chạy K-Means với số lượng cụm $K$ từ 1 đến 10 và vẽ lại đồ thị hàm mất mát WCSS:

![Đồ thị Elbow Method](elbow_method.png)

**Nhận xét:** Đồ thị WCSS giảm cực kì nhanh từ $K=1$ đến $K=3$, sau đó từ $K=3$ đến $K=10$ đồ thị thoải dần và tốc độ giảm không đáng kể. Điểm khuỷu tay xuất hiện rõ rệt tại **K = 3**, trùng khớp hoàn toàn với số lượng loài thực tế của bộ dữ liệu Iris.

---

## 🚀 Hướng dẫn chạy chương trình

### Yêu cầu hệ thống:
Dự án yêu cầu cài đặt sẵn Python 3.x cùng các thư viện sau:
```bash
pip install numpy pandas matplotlib notebook
```

### Các bước chạy:
1. **Kiểm tra tối ưu hóa khoảng cách**:
   Chạy file kiểm thử để kiểm tra tính chính xác của hàm tính khoảng cách tối ưu:
   ```bash
   python test.py
   ```
2. **Khởi chạy Notebook**:
   Mở Jupyter Notebook để xem toàn bộ lời giải chi tiết lý thuyết, code thực hành và các phân tích thực nghiệm:
   ```bash
   jupyter notebook 24122029.ipynb
   ```
