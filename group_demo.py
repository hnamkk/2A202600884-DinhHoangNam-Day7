"""
group_demo.py — Bài nhóm: Domain Luật Hình sự Việt Nam
Chiến lược: Parent-Child Chunking
  - Parent = toàn bộ một Điều luật  (dùng làm context cho LLM)
  - Child  = từng Khoản bên trong Điều đó (dùng để search/retrieval chính xác)

Chạy:
  $env:PYTHONIOENCODING="utf-8"; python group_demo.py
"""
from __future__ import annotations
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(encoding="utf-8")

# Đọc .env thủ công (không cần python-dotenv)
_env_file = Path(".env")
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from src.models import Document
from src.store import EmbeddingStore
from src.chunking import ChunkingStrategyComparator
from src.embeddings import MockEmbedder, LocalEmbedder, OpenAIEmbedder

# ── Chọn embedding function theo .env ────────────────────────────────────────
_provider = os.environ.get("EMBEDDING_PROVIDER", "mock").lower()
if _provider == "local":
    try:
        _embedder = LocalEmbedder()
        print(f"Embedding backend: {_embedder.model_name}")
    except Exception as e:
        print(f"Local embedder thất bại ({e}) → fallback mock")
        _embedder = MockEmbedder()
elif _provider == "openai":
    _embedder = OpenAIEmbedder()
    print(f"Embedding backend: {_embedder.model_name}")
else:
    _embedder = MockEmbedder()
    print("Embedding backend: mock (kết quả không có nghĩa semantic)")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. ĐỌC FILE MARKDOWN ĐÃ CHUYỂN TỪ PDF
# ═══════════════════════════════════════════════════════════════════════════════
MD_FILE = Path("data/luat_dan_su_hinh_su.md")

if not MD_FILE.exists():
    print("ERROR: Chưa có data/luat_dan_su_hinh_su.md — chạy chuyển đổi PDF trước.")
    sys.exit(1)

content = MD_FILE.read_text(encoding="utf-8")
print(f"Đã đọc file: {len(content):,} ký tự\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PHÂN LOẠI CHỦ ĐỀ THEO SỐ ĐIỀU
# ═══════════════════════════════════════════════════════════════════════════════
def classify_chapter(dieu_num: int) -> str:
    """Phân loại chủ đề của Điều luật dựa trên số điều."""
    if dieu_num <= 107:
        return "quy_dinh_chung_va_hinh_phat"
    elif dieu_num <= 122:
        return "toi_xam_pham_an_ninh_quoc_gia"
    elif dieu_num <= 156:
        return "toi_xam_pham_tinh_mang_suc_khoe"
    elif dieu_num <= 167:
        return "toi_xam_pham_nhan_pham"
    elif dieu_num <= 199:
        return "toi_xam_pham_so_huu"
    elif dieu_num <= 246:
        return "toi_xam_pham_trat_tu_quan_ly"
    elif dieu_num <= 314:
        return "toi_pham_ma_tuy_moi_truong"
    else:
        return "toi_pham_khac"


# ═══════════════════════════════════════════════════════════════════════════════
# 3. PARENT-CHILD CHUNKING
# ═══════════════════════════════════════════════════════════════════════════════
# Regex nhận diện tiêu đề Điều (## **Điều X. Tên điều**)
ARTICLE_PATTERN = re.compile(
    r"## \*\*Điều\s+(\d+)\.\s*([^\*\n]+)\*\*\s*\n(.*?)(?=## \*\*Điều\s+\d+\.|## \*\*Chương|## \*\*Phần|$)",
    re.DOTALL,
)

# Regex tách từng Khoản bên trong một Điều (1., 2., 3. ...)
KHOAN_PATTERN = re.compile(
    r"(?:^|\n)(\d+)\.\s+(.+?)(?=\n\d+\.\s+|\Z)",
    re.DOTALL,
)

parent_docs: list[Document] = []   # Một Document = một Điều luật hoàn chỉnh
child_docs: list[Document] = []    # Một Document = một Khoản trong Điều

# Ánh xạ parent_id -> nội dung đầy đủ của Điều cha (tra cứu nhanh)
parent_lookup: dict[str, str] = {}

for match in ARTICLE_PATTERN.finditer(content):
    dieu_num  = int(match.group(1))
    ten_dieu  = match.group(2).strip()
    body_text = match.group(3).strip()

    # Bỏ qua Điều quá ngắn (header rỗng hoặc lỗi parse)
    if len(body_text) < 30:
        continue

    parent_id = f"dieu_{dieu_num:04d}"
    chuong    = classify_chapter(dieu_num)
    parent_content = f"## **Điều {dieu_num}. {ten_dieu}**\n\n{body_text}"

    # ── Parent Document (toàn bộ Điều) ──────────────────────────────────────
    parent_doc = Document(
        id=parent_id,
        content=parent_content,
        metadata={
            "dieu_so"  : dieu_num,
            "ten_dieu" : ten_dieu[:80],
            "chuong"   : chuong,
            "loai_luat": "hinh_su",
            "nguon"    : "BLHS_2015_sua_doi_2025",
            "chunk_type": "parent",
        },
    )
    parent_docs.append(parent_doc)
    parent_lookup[parent_id] = parent_content

    # ── Child Documents (từng Khoản) ─────────────────────────────────────────
    khoans = KHOAN_PATTERN.findall(body_text)
    if khoans:
        for khoan_num, khoan_text in khoans:
            khoan_text = khoan_text.strip()
            if len(khoan_text) < 20:
                continue
            child_id = f"{parent_id}_khoan_{khoan_num}"
            child_content = (
                f"Điều {dieu_num}. {ten_dieu} — Khoản {khoan_num}:\n{khoan_text}"
            )
            child_docs.append(Document(
                id=child_id,
                content=child_content,
                metadata={
                    "dieu_so"   : dieu_num,
                    "ten_dieu"  : ten_dieu[:80],
                    "khoan_so"  : int(khoan_num),
                    "parent_id" : parent_id,
                    "chuong"    : chuong,
                    "loai_luat" : "hinh_su",
                    "nguon"     : "BLHS_2015_sua_doi_2025",
                    "chunk_type": "child",
                },
            ))
    else:
        # Điều chỉ có 1 khoản không đánh số → tạo 1 child duy nhất
        child_docs.append(Document(
            id=f"{parent_id}_khoan_1",
            content=f"Điều {dieu_num}. {ten_dieu}:\n{body_text}",
            metadata={
                "dieu_so"   : dieu_num,
                "ten_dieu"  : ten_dieu[:80],
                "khoan_so"  : 1,
                "parent_id" : parent_id,
                "chuong"    : chuong,
                "loai_luat" : "hinh_su",
                "nguon"     : "BLHS_2015_sua_doi_2025",
                "chunk_type": "child",
            },
        ))

print(f"✓ Đã tạo {len(parent_docs)} Parent chunks (Điều luật)")
print(f"✓ Đã tạo {len(child_docs)} Child chunks (Khoản)")
if parent_docs:
    print(f"  Phạm vi: Điều {parent_docs[0].metadata['dieu_so']} → "
          f"Điều {parent_docs[-1].metadata['dieu_so']}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NẠP VÀO VECTOR STORE
#    → Chỉ index Child chunks (để search chính xác theo Khoản)
#    → Parent được giữ trong parent_lookup (tra cứu theo ID)
# ── 4. NẠP VÀO VECTOR STORE ──────────────────────────────────────────────────
child_store = EmbeddingStore(collection_name="luat_hinh_su_child", embedding_fn=_embedder)
if child_store.get_collection_size() > 0:
    print(f"✓ Phát hiện dữ liệu cũ trong Vector DB ({child_store.get_collection_size()} chunks). Bỏ qua bước sinh vector!")
else:
    print("Vector DB trống. Đang nạp Child chunks vào EmbeddingStore...")
    child_store.add_documents(child_docs)
    print(f"✓ Đã lưu {child_store.get_collection_size()} child chunks\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. HÀM PARENT-CHILD RETRIEVAL
#    → Search trên Child → lấy parent_id → trả về Parent context
# ═══════════════════════════════════════════════════════════════════════════════
def parent_child_search(
    query: str,
    top_k: int = 3,
    metadata_filter: dict | None = None,
) -> list[dict[str, Any]]:
    """
    Parent-Child Retrieval:
      1. Tìm top_k Child chunks tương đồng nhất với query.
      2. De-duplicate theo parent_id (mỗi Điều chỉ xuất hiện 1 lần).
      3. Trả về Parent context (toàn bộ Điều) kèm score và metadata.
    """
    if metadata_filter:
        child_hits = child_store.search_with_filter(
            query, top_k=top_k * 3, metadata_filter=metadata_filter
        )
    else:
        child_hits = child_store.search(query, top_k=top_k * 3)

    seen_parents: set[str] = set()
    results = []
    for hit in child_hits:
        pid = hit["metadata"].get("parent_id", hit["id"])
        if pid in seen_parents:
            continue
        seen_parents.add(pid)
        parent_text = parent_lookup.get(pid, hit["content"])
        results.append({
            "parent_id"    : pid,
            "parent_content": parent_text,
            "matched_child" : hit["content"][:200],   # preview Khoản trúng
            "score"        : hit["score"],
            "metadata"     : hit["metadata"],
        })
        if len(results) >= top_k:
            break
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 6. BENCHMARK QUERIES
# ── 4. KIỂM TRA PHÍM CHẠY TỪNG QUERY TÙY Ý (sys.argv) ─────────────────────────
if len(sys.argv) > 1:
    user_query = " ".join(sys.argv[1:])
    print("=" * 70)
    print(f"TRUY VẤN TÙY CHỌN: \"{user_query}\"")
    print("=" * 70)
    
    # 1. Retrieval
    results = parent_child_search(user_query, top_k=3)
    print("\n🔍 Kết quả tìm kiếm (Top-3):")
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        print(f"  #{i} score={r['score']:.3f} | Điều {meta.get('dieu_so','?')}. {meta.get('ten_dieu','')}")
        print(f"     [Child trúng] {r['matched_child'].replace(chr(10), ' ')[:180]}...")
        
    # 2. RAG Agent Answer
    print("\n💬 Câu trả lời của RAG Agent:")
    # Định nghĩa lại hàm phụ trợ để tránh lỗi scope
    def _simple_llm(prompt: str) -> str:
        lines = prompt.split("\n")
        ctx_lines, in_ctx = [], False
        for line in lines:
            if line.startswith("Context:"):
                in_ctx = True
                continue
            if line.startswith("Question:"):
                break
            if in_ctx and line.strip():
                ctx_lines.append(line.strip())
        summary = " | ".join(ctx_lines[:4])
        return f"[Agent] Dựa trên các điều luật liên quan:\n  {summary[:450]}..."
        
    context = "\n\n---\n\n".join(r["parent_content"] for r in results)
    prompt = (
        f"Bạn là trợ lý pháp lý chuyên về Luật Hình sự Việt Nam.\n"
        f"Context:\n{context}\n\n"
        f"Question: {user_query}\n\n"
        f"Answer:"
    )
    print(_simple_llm(prompt))
    print("=" * 70)
    sys.exit(0)

# ── 5. Chạy 5 Benchmark Queries mặc định ─────────────────────────────────────
BENCHMARK_QUERIES = [
    ("Q1", "Tội cố ý gây thương tích bị xử lý như thế nào?"),
    ("Q2", "Tuổi nào thì phải chịu trách nhiệm hình sự?"),
    ("Q3", "Hình phạt tù chung thân áp dụng khi nào?"),
    ("Q4", "Tội trộm cắp tài sản bị phạt tù tối đa bao nhiêu năm?"),
    ("Q5", "Tội phạm là gì theo Bộ luật Hình sự?"),
]

print("=" * 70)
print("BENCHMARK QUERIES — PARENT-CHILD RETRIEVAL")
print("=" * 70)

for qid, query in BENCHMARK_QUERIES:
    print(f"\n{qid}: {query}")
    print("-" * 60)
    results = parent_child_search(query, top_k=3)
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        print(f"  #{i} score={r['score']:.3f} | "
              f"Điều {meta.get('dieu_so','?')}. {meta.get('ten_dieu','')[:50]}")
        print(f"     [Child trúng] {r['matched_child'].replace(chr(10), ' ')[:150]}...")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. SEARCH WITH METADATA FILTER
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SEARCH WITH FILTER — Chỉ trong nhóm 'toi_xam_pham_so_huu'")
print("=" * 70)
q = "Trộm cắp tài sản bị xử lý thế nào?"
filtered = parent_child_search(q, top_k=3, metadata_filter={"chuong": "toi_xam_pham_so_huu"})
print(f"\nQuery: {q}")
for i, r in enumerate(filtered, 1):
    meta = r["metadata"]
    print(f"  #{i} score={r['score']:.3f} | Điều {meta.get('dieu_so','?')}. {meta.get('ten_dieu','')[:60]}")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. SO SÁNH CHUNKING STRATEGIES (Baseline vs Parent-Child)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SO SÁNH CHUNKING STRATEGIES")
print("=" * 70)

# Lấy Điều 173 (Tội trộm cắp) làm mẫu so sánh
sample_parent = next(
    (d for d in parent_docs if d.metadata["dieu_so"] == 173),
    parent_docs[min(20, len(parent_docs) - 1)]
)
sample_child_count = sum(
    1 for d in child_docs if d.metadata.get("parent_id") == sample_parent.id
)

print(f"\nTài liệu mẫu: {sample_parent.id} — {sample_parent.metadata['ten_dieu']}")
print(f"  Độ dài: {len(sample_parent.content):,} ký tự\n")

# Baseline với 3 chiến lược có sẵn
baseline = ChunkingStrategyComparator().compare(sample_parent.content, chunk_size=300)
rows = []
for strat, stats in baseline.items():
    rows.append((strat, stats["count"], stats["avg_length"]))

# Thêm dòng Parent-Child
rows.append(("parent_child", sample_child_count, len(sample_parent.content)))

print(f"  {'Strategy':<25} {'Chunks':>7} {'Avg length':>12}")
print(f"  {'-'*45}")
for strat, count, avg in rows:
    marker = " ◄ đang dùng" if strat == "parent_child" else ""
    print(f"  {strat:<25} {count:>7} {avg:>12.0f}{marker}")

print("""
  Nhận xét:
  • FixedSize/Sentence/Recursive có thể cắt đôi một Khoản → mất logic pháp lý.
  • Parent-Child giữ nguyên cấu trúc Khoản, search chính xác, context đầy đủ.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. DEMO RAG AGENT với Parent-Child Context
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("DEMO RAG AGENT — Parent-Child Context")
print("=" * 70)

def simple_llm(prompt: str) -> str:
    """Mock LLM: trích xuất và tóm tắt phần Context từ prompt."""
    lines = prompt.split("\n")
    ctx_lines, in_ctx = [], False
    for line in lines:
        if line.startswith("Context:"):
            in_ctx = True
            continue
        if line.startswith("Question:"):
            break
        if in_ctx and line.strip():
            ctx_lines.append(line.strip())
    summary = " | ".join(ctx_lines[:4])
    return f"[Agent] Dựa trên {len(ctx_lines)} dòng điều luật liên quan:\n  {summary[:400]}..."


def rag_answer(question: str, top_k: int = 3) -> str:
    """RAG với Parent-Child: search child → lấy parent làm context."""
    hits = parent_child_search(question, top_k=top_k)
    # Dùng Parent content (đầy đủ) làm context cho LLM
    context = "\n\n---\n\n".join(r["parent_content"] for r in hits)
    prompt = (
        f"Bạn là trợ lý pháp lý chuyên về Luật Hình sự Việt Nam.\n"
        f"Trả lời câu hỏi dựa CHÍNH XÁC vào các điều luật sau:\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
    return simple_llm(prompt)


questions = [
    "Tội phạm là gì và được phân loại như thế nào?",
    "Người bao nhiêu tuổi phải chịu trách nhiệm hình sự?",
]

for q in questions:
    print(f"\n❓ {q}")
    ans = rag_answer(q, top_k=3)
    print(f"💬 {ans}\n")

print("=" * 70)
print("✓ Hoàn thành! Hệ thống RAG Parent-Child — Luật Hình sự đã sẵn sàng.")
print(f"  Parents: {len(parent_docs)} Điều | Children: {len(child_docs)} Khoản")
print("=" * 70)
