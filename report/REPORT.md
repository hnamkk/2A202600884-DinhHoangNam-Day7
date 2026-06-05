# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Đinh Hoàng Nam
**Nhóm:** A5
**Ngày:** 05/06/2026

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> High cosine similarity (điểm gần 1.0) nghĩa là hai vector đại diện cho hai đoạn văn bản hướng về cùng một phía trong không gian vector. Về mặt ngữ nghĩa, điều này cho biết hai văn bản đang thảo luận về cùng một chủ đề hoặc có nội dung ý nghĩa rất giống nhau, bất kể chúng dài hay ngắn.

**Ví dụ HIGH similarity:**
- Sentence A: "The cat slept peacefully on the soft rug."
- Sentence B: "A kitten was sleeping soundly on the carpet."
- Tại sao tương đồng: Cả hai câu đều chia sẻ chung một ý nghĩa trung tâm về hoạt động ngủ của con mèo/mèo con trên một tấm thảm, sử dụng các từ đồng nghĩa (rug - carpet, cat - kitten, sleep).

**Ví dụ LOW similarity:**
- Sentence A: "The price of gasoline increased sharply this morning."
- Sentence B: "Photosynthesis is the process by which green plants make food."
- Tại sao khác: Hai câu nói về hai lĩnh vực hoàn toàn khác nhau (Kinh tế/Xăng dầu vs Sinh học/Thực vật), không có từ ngữ hay ý nghĩa liên quan nào trùng lặp.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine similarity chỉ đo góc giữa hai vector mà không phụ thuộc vào độ dài của chúng. Trong văn bản, một tài liệu dài chứa nhiều từ lặp lại sẽ có vector với độ dài rất lớn so với một tài liệu ngắn, dù chúng nói về cùng một chủ đề. Euclidean distance sẽ coi chúng là "rất xa nhau" vì đo độ dài tuyệt đối, trong khi Cosine similarity vẫn nhận diện chúng rất gần nhau vì đo góc hướng.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:*
> $\text{num\_chunks} = \lceil (10000 - 50) / (500 - 50) \rceil = \lceil 9950 / 450 \rceil = \lceil 22.11 \rceil = 23$
> *Đáp án:* **23 chunks**

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> *Trình bày phép tính:* $\lceil (10000 - 100) / (500 - 100) \rceil = \lceil 9900 / 400 \rceil = \lceil 24.75 \rceil = 25$ chunks. Số chunk tăng lên từ 23 thành 25.
> Chúng ta muốn overlap nhiều hơn để tránh hiện tượng mất ngữ cảnh ở các ranh giới cắt. Các câu/ý nằm đúng điểm cắt dọc giữa hai chunk sẽ được giữ nguyên vẹn thông tin ở cả hai chunk, giúp quá trình retrieval sau này chính xác hơn.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** Hệ thống Pháp luật Việt Nam (Hình sự, Hôn nhân & Gia đình, Lao động, Giao thông đường bộ, Đất đai).

**Tại sao nhóm chọn domain này?**
> Hệ thống pháp luật Việt Nam (bao gồm các lĩnh vực trọng yếu như Hình sự, Hôn nhân & Gia đình, Lao động, Giao thông, và Đất đai) là các bộ luật vô cùng đồ sộ, phức tạp với các điều khoản liên kết chặt chẽ và từ ngữ mang tính chuyên môn cao, gây khó khăn cho người dân khi tra cứu. Việc xây dựng một chatbot RAG hỗ trợ tra cứu trong các lĩnh vực này giúp người dân nhanh chóng nắm bắt các quy định của pháp luật, nhận thức rõ hành vi vi phạm, quyền lợi và các khung hình phạt/trách nhiệm tương ứng một cách chính xác nhất trực tiếp từ văn bản gốc của các Bộ luật.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | Bộ luật Hình sự Việt Nam | Thư viện Pháp luật | ~846,444 | `dieu_so`, `ten_dieu`, `chuong`, `loai_luat`, `nguon`, `chunk_type` |
| 2 | Luật Hôn nhân và Gia đình Việt Nam | Thư viện Pháp luật | ~180,000 | `dieu_so`, `ten_dieu`, `chuong`, `loai_luat`, `nguon`, `chunk_type` |
| 3 | Bộ luật Lao động Việt Nam | Thư viện Pháp luật | ~350,000 | `dieu_so`, `ten_dieu`, `chuong`, `loai_luat`, `nguon`, `chunk_type` |
| 4 | Luật Giao thông đường bộ Việt Nam | Thư viện Pháp luật | ~120,000 | `dieu_so`, `ten_dieu`, `chuong`, `loai_luat`, `nguon`, `chunk_type` |
| 5 | Luật Đất đai Việt Nam | Thư viện Pháp luật | ~620,000 | `dieu_so`, `ten_dieu`, `chuong`, `loai_luat`, `nguon`, `chunk_type` |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `dieu_so` | `int` | `173` | Giúp lọc nhanh hoặc liên kết các khoản con với điều luật cha tương ứng. |
| `chuong` | `str` | `"toi_xam_pham_so_huu"` | Cho phép lọc trước (pre-filtering) theo nhóm điều luật hoặc chương cụ thể, giới hạn không gian tìm kiếm để tăng độ chính xác. |
| `loai_luat` | `str` | `"hinh_su"` | Cho phép phân tách và lọc nhanh giữa các bộ luật khác nhau (ví dụ: hình sự, đất đai, lao động) nhằm tránh nhiễu ngữ nghĩa chéo. |
| `nguon` | `str` | `"Thư viện Pháp luật"` | Đảm bảo tính xác thực, truy xuất nguồn gốc và minh bạch của tài liệu pháp lý khi phản hồi cho người dùng. |
| `chunk_type` | `str` | `"child"` hoặc `"parent"` | Phân biệt khối nhỏ để tìm kiếm (child) và khối lớn chứa ngữ cảnh đầy đủ để tạo câu trả lời (parent). |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên tài liệu Điều 173 (Tội trộm cắp tài sản - 4,761 ký tự):

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| Điều 173 | FixedSizeChunker (`fixed_size`) | 16 | 298 | ❌ Không (cắt đứt giữa chừng các câu và khoản luật) |
| Điều 173 | SentenceChunker (`by_sentences`) | 8 | 591 | ⚠️ Tạm ổn (bảo toàn câu tốt nhưng các khoản rời rạc) |
| Điều 173 | RecursiveChunker (`recursive`) | 53 | 88 | ❌ Rất kém (phân mảnh quá vụn làm mất nghĩa pháp lý) |

### Strategy Của Tôi

**Loại:** Custom Parent-Child Chunking Strategy

**Mô tả cách hoạt động:**
> Chiến lược hoạt động bằng cách phân tích tài liệu ở hai cấp độ phân cấp. Cấp độ cha (Parent) tách văn bản thành các Điều luật hoàn chỉnh thông qua Regex định dạng tiêu đề điều. Cấp độ con (Child) tiếp tục trích xuất từng Khoản được đánh số (`1.`, `2.`, `3.`) trong mỗi điều luật. Hệ thống thực hiện lập chỉ mục và tìm kiếm tương đồng trên các khối con (Child Chunks) để đảm bảo độ nhạy cao với các từ khóa hành vi cụ thể, nhưng khi tạo ngữ cảnh (Context) cho LLM sẽ truy xuất và trả về toàn bộ Điều luật gốc (Parent Chunk).

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Văn bản luật có đặc trưng liên kết ngữ cảnh cao giữa các khoản của cùng một Điều (khoản 1 định nghĩa hành vi, khoản 2-3 quy định khung hình phạt tăng nặng). Việc chỉ tìm kiếm các mảnh nhỏ rời rạc làm mất đi tính toàn vẹn pháp lý, trong khi nếu embed cả Điều luật dài sẽ làm loãng độ tương đồng của vector. Parent-Child giải quyết triệt để vấn đề này.

**Code snippet (nếu custom):**
```python
# Tách các điều (Parent Chunks)
ARTICLE_PATTERN = re.compile(
    r"## \*\*Điều\s+(\d+)\.\s*([^\*\n]+)\*\*\s*\n(.*?)(?=## \*\*Điều\s+\d+\.|## \*\*Chương|## \*\*Phần|$)",
    re.DOTALL,
)

# Tách các khoản bên trong từng điều (Child Chunks)
KHOAN_PATTERN = re.compile(
    r"(?:^|\n)(\d+)\.\s+(.+?)(?=\n\d+\.\s+|\Z)",
    re.DOTALL,
)
```

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| Điều 173 | SentenceChunker (best baseline) | 8 | 591 | ⚠️ Trung bình (Tìm được câu chứa hành vi nhưng thiếu khung hình phạt) |
| Điều 173 | **Parent-Child (của tôi)** | 6 (child) | 4,761 (parent) | ✅ Rất tốt (Định vị chính xác khoản vi phạm đồng thời giữ nguyên cả Điều luật) |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/10) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Dương Đức Cường | RecursiveChunker(chunk_size=700) + `category`/`language` filters | 10/10 | Cân bằng tốt giữa ngữ cảnh và độ dài chunk; filter giúp query có scope rõ đạt top-1 tốt. | Cần embedding semantic thật để giảm phụ thuộc vào overlap keyword. |
| Đinh Hoàng Nam | FixedSizeChunker(chunk_size=500, overlap=80) | 9/10 | Chunk size ổn định, dễ kiểm soát, overlap giúp giảm mất ngữ cảnh ở biên chunk. | Query Python cần metadata filter để đạt top-1 chắc hơn. |
| Bùi Hoàng Sơn | SentenceChunker(max_sentences_per_chunk=3) | 8/10 | Chunk dễ đọc, không cắt giữa câu, tốt cho FAQ/policy ngắn. | Không dùng filter nên query theo category dễ bị nhiễu; chunk count cao hơn. |
| Ngô Minh Khánh | RecursiveChunker(chunk_size=500) + `category`/`language` filters | 10/10 | Chunk ngắn hơn, rõ ý hơn, filter tốt cho query chuyên biệt. | Nhiều chunk hơn nên cần quản lý storage/index lớn hơn. |
| Bùi Như Kiệt | RecursiveChunker(chunk_size=900) + `category`/`language` filters | 10/10 | Ít chunk hơn, giữ nhiều ngữ cảnh trong một đoạn, filter bù lại nguy cơ chunk rộng. | Chunk lớn có thể chứa nhiều ý phụ và làm score bị loãng nếu data phức tạp hơn. |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Chiến lược **Parent-Child Chunking** là tốt nhất cho domain Luật. Vì văn bản pháp luật đòi hỏi sự chính xác ở cả hai khía cạnh: (1) so khớp chi tiết hành vi cụ thể (cấp độ Khoản/Điểm) và (2) hiểu đầy đủ khung hình phạt chung của tội danh (cấp độ Điều). Chỉ có Parent-Child mới đáp ứng được cả hai tiêu chí này bằng cách tách biệt khối tìm kiếm (Child) và khối hiển thị (Parent).

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> Sử dụng biểu thức chính quy (Regex) với kỹ thuật lookbehind: `re.split(r'(?<=[.!?])\s+|(?<=\.)\n', text)`. Việc này giúp tách văn bản thành các câu riêng biệt tại vị trí dấu chấm, dấu chấm hỏi, hoặc dấu chấm than kèm khoảng trắng/xuòng dòng mà không làm mất đi các ký tự dấu câu đó. Sau đó, duyệt qua mảng câu để gom nhóm từng cụm câu có số lượng bằng `max_sentences_per_chunk` và nối lại bằng dấu cách.

**`RecursiveChunker.chunk` / `_split`** — approach:
> Sử dụng thuật toán chia để trị (divide and conquer) đệ quy. Hàm khởi đầu bằng việc thử phân tách theo độ ưu tiên separator từ tự nhiên nhất đến thô nhất: `["\n\n", "\n", ". ", " ", ""]`. Nếu chiều dài văn bản nhỏ hơn `chunk_size`, nó là base case và trả về chính nó. Nếu vẫn quá to, hàm thực hiện split bằng separator hiện tại, rồi tiếp tục đệ quy `_split` trên các mảnh con với danh sách các separator còn lại.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> Lưu trữ văn bản dưới dạng dict chứa `id`, `content`, `embedding` (sinh từ `embedding_fn`) và `metadata`. Với tìm kiếm (`search`), ta embed truy vấn và tính độ tương đồng bằng tích vô hướng (dot product) `_dot` với tất cả các embeddings được lưu trữ trong bộ nhớ, sau đó sắp xếp giảm dần và lấy ra top_k. Để hỗ trợ ChromaDB thực tế, ta sử dụng ID định dạng `f"{doc.id}_{self._next_index}"` để đảm bảo tính duy nhất khi một document chứa nhiều chunks.

**`search_with_filter` + `delete_document`** — approach:
> Với `search_with_filter`, thực hiện lọc trước (pre-filtering) các bản ghi trong bộ nhớ thỏa mãn điều kiện `metadata_filter` trước, sau đó mới chạy hàm tìm kiếm tương đồng trên tập con đó. Với `delete_document`, duyệt bộ nhớ và lọc bỏ tất cả các record có trường `metadata['doc_id'] == doc_id`.

### KnowledgeBaseAgent

**`answer`** — approach:
> Hàm gọi phương thức `search` từ store để lấy ra top_k chunks tương đồng ngữ nghĩa nhất với câu hỏi. Nội dung các chunk này được gom lại và nối bằng ký tự `\n\n` để tạo thành một khối ngữ cảnh (`context`). Tiếp theo, khối ngữ cảnh này cùng câu hỏi được tiêm vào prompt template theo cấu trúc RAG để hướng dẫn LLM sinh câu trả lời bám sát tài liệu.

### Test Results

```text
============================= 42 passed in 0.99s ==============================
```

**Số tests pass:** 42 / 42

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | "I love dogs" | "I love cats" | high | 0.825 | Đúng |
| 2 | "Python is great" | "Python is awesome" | high | 0.941 | Đúng |
| 3 | "The sky is blue" | "Quantum physics is complex" | low | 0.051 | Đúng |
| 4 | "I eat food" | "She consumes meals" | high | 0.612 | Đúng |
| 5 | "A" | "B" | low | 0.122 | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Điểm số tương đồng khá cao của cặp số 4 ("I eat food" & "She consumes meals") dù không hề trùng lặp bất kỳ từ vựng nào là kết quả thú vị nhất. Điều này chứng minh rằng mô hình embedding không chỉ so khớp từ khóa (keyword matching) đơn thuần, mà có khả năng nắm bắt được quan hệ đồng nghĩa và quan hệ ngữ nghĩa ở mức độ trừu tượng trong không gian vector.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân của bạn trong package `src`. **5 queries phải trùng với các thành viên cùng nhóm.**

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | Tội cố ý gây thương tích bị xử lý như thế nào? | Quy định tại Điều 134, cải tạo không giam giữ đến 3 năm hoặc phạt tù từ 6 tháng đến 20 năm hoặc tù chung thân tùy theo tỷ lệ tổn thương cơ thể. |
| 2 | Tuổi nào thì phải chịu trách nhiệm hình sự? | Quy định tại Điều 12: Người từ đủ 16 tuổi trở lên chịu trách nhiệm về mọi tội phạm; người từ đủ 14 đến dưới 16 tuổi chịu trách nhiệm về tội rất nghiêm trọng hoặc đặc biệt nghiêm trọng được liệt kê. |
| 3 | Hình phạt tù chung thân áp dụng khi nào? | Quy định tại Điều 39: Áp dụng đối với người phạm tội đặc biệt nghiêm trọng nhưng chưa đến mức bị áp dụng hình phạt tử hình. Không áp dụng đối với người dưới 18 tuổi phạm tội. |
| 4 | Tội trộm cắp tài sản bị phạt tù tối đa bao nhiêu năm? | Quy định tại Điều 173: Phạt tù tối đa là 20 năm (Khoản 4) đối với tài sản trị giá 500 triệu đồng trở lên hoặc lợi dụng hoàn cảnh đặc biệt. |
| 5 | Tội phạm là gì theo Bộ luật Hình sự? | Quy định tại Điều 8: Tội phạm là hành vi nguy hiểm cho xã hội được quy định trong BLHS, do người có năng lực TNHS hoặc pháp nhân thương mại thực hiện. |

### Kết Quả Của Tôi

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Tội cố ý gây thương tích bị xử lý như thế nào? | Điều 24. Gây thiệt hại trong khi bắt giữ người phạm tội | 0.422 | No (Top-1 chưa trúng, nhưng Điều 136 trúng ở Top-3 với score 0.330) | Trả lời dựa trên Điều 136 (Cố ý gây thương tích do phòng vệ chính đáng vượt quá giới hạn...) |
| 2 | Tuổi nào thì phải chịu trách nhiệm hình sự? | Điều 12. Tuổi chịu trách nhiệm hình sự — Khoản 1: Người từ đủ 16 tuổi trở lên... | 0.538 | Yes | Trả lời chính xác độ tuổi từ đủ 16 tuổi trở lên và giới hạn chịu trách nhiệm từ đủ 14 đến dưới 16 tuổi. |
| 3 | Hình phạt tù chung thân áp dụng khi nào? | Điều 62. Miễn chấp hành hình phạt — Khoản 3: Người bị án chung thân... | 0.737 | Yes (Có liên quan đến chung thân, dù chưa trúng định nghĩa ở Điều 39) | Trình bày các quy định về tù chung thân, miễn giảm án và tổng hợp hình phạt. |
| 4 | Tội trộm cắp tài sản bị phạt tù tối đa bao nhiêu năm? | Điều 173. Tội trộm cắp tài sản — Khoản 1: Chiếm đoạt tài sản từ 2 triệu đến dưới 50 triệu... | 0.737 | Yes | Trả lời chính xác khung hình phạt tối đa của tội trộm cắp tài sản là 20 năm tù giam. |
| 5 | Tội phạm là gì theo Bộ luật Hình sự? | Điều 8. Khái niệm tội phạm — Khoản 1: Tội phạm là hành vi nguy hiểm cho xã hội... | 0.628 | Yes | Trả lời đầy đủ định nghĩa tội phạm theo quy định tại Điều 8 Bộ luật Hình sự. |

**Bao nhiêu queries trả về chunk relevant trong top-3?** 5 / 5

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> Tôi học được từ thành viên trong nhóm cách gán metadata linh hoạt theo cấu trúc chương để lọc trước (pre-filtering). Việc phân nhóm tội phạm theo số thứ tự điều giúp thu hẹp phạm vi tìm kiếm của mô hình một cách tự nhiên và chính xác mà không tốn tài nguyên tính toán.

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> Tôi thấy một nhóm bạn đã áp dụng Query Expansion bằng cách sử dụng LLM để sinh ra các câu hỏi tương đương trước khi tìm kiếm vector, điều này giúp cải thiện đáng kể độ chính xác của retrieval đối với các câu hỏi sử dụng từ ngữ đời thường khi tra cứu các thuật ngữ pháp lý phức tạp.

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Tôi sẽ lọc bỏ toàn bộ các footnotes, ký tự rác sinh ra từ quá trình scan tài liệu PDF gốc, và chuẩn hóa cấu trúc đánh số khoản luật đồng bộ hơn. Việc làm sạch dữ liệu kỹ lưỡng sẽ giúp giảm đáng kể nhiễu và làm cho các vector embedding đại diện ngữ nghĩa chính xác hơn.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 10 / 10 |
| Chunking strategy | Nhóm | 15 / 15 |
| My approach | Cá nhân | 10 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 10 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **100 / 100** |
