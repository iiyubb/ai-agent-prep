"""
STEP 3: 청킹 + 표지 제거 + 줄바끔 정규화
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = 'data/kb_driver.pdf'

"""
노이즈 페이지 범위
- 1~18p: 표지, 목차, 약관 이용 가이드북
- 19~64p: 약관 요약서 -> 유지
- 65~71p: 개인신용정보 안내
- 72p~: 본문 시작 -> 유지
"""
NOISE_RANGES = [
    (0, 17),
    (64, 71)
]

def is_noise_page(page_idx: int) -> bool:
    for start, end in NOISE_RANGES:
        if (start <= page_idx < end):
            return True
    return False

def normalize_pdf_text(text: str) -> str:
    """
    PDF에서 추출한 텍스트의 시각적 줄넘김을 정규화 한다
    - 진짜 문단 구분(\n\n)은 살리고, 시각적 줄넘김(\n)만 공백으로 치환
    """
    
    text = text.replace("\n\n", "[[PARA]]")
    text = text.replace("\n", " ")
    text = text.replace("[[PARA]]", "\n\n")
    
    while "  " in text: # 띄어쓰기 두 칸일 경우
        text = text.replace("  ", " ")
    return text.strip()

# 1. PDF 로드
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"원본 페이지 수: {len(pages)}")

# 2. 노이즈 페이지 제거
pages_clean = [p for i, p in enumerate(pages) if not is_noise_page(i)]
print(f"노이즈 제거: {len(pages)} -> {len(pages_clean)} 페이지")

# 3. 줄바꿈 정규화
for page in pages_clean:
    page.page_content = normalize_pdf_text(page.page_content)
print("줄바꿈 정규화 완료")

# 4. 정규화 결과 확인
# 노이즈 제거 후엔 인덱스가 바뀌므로 page_label로 찾는다
sample_page = next(
    (p for p in pages_clean if p.metadata.get("page_label")=="257"),
    pages_clean[len(pages_clean) // 2]
)
print("\n" + "=" * 60)
print(f"정규화 후 샘플 (page_label={sample_page.metadata.get('page_label')}, 앞 500자)")
print("=" * 60)
print(sample_page.page_content[:500])

# 5. RecursiveCharacterTextSplitter 설정
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=[
        "\n\n",
        "\n",
        ". ",
        "。",
        " ",
        "",
    ],
    length_function=len
)

# 6. 청킹
chunks = splitter.split_documents(pages_clean)
print(f"청크 개수: {len(chunks)}")

# 7. 청크 사이즈 분포
sizes = [len(c.page_content) for c in chunks]
print(f"\n청크 사이즈 분포")
print(f"    최소: {min(sizes)}자 / 최대: {max(sizes)}자 / 평균: {sum(sizes) // len(sizes)}자")

# 너무 작은 청크 비율 확인 (의미없는 조각 탐지)
tiny = sum(1 for s in sizes if s<100)
print(f"    100자 미만 청크: {tiny}개 ({tiny / len(sizes) * 100:.1f}%)")

# 청크 샘플 출력
print("\n" + "=" * 60)
print("청크 샘플 (앞/중간/뒤)")
print("=" * 60)
for label, idx in [("처음", 0), ("중간", len(chunks) // 2), ("끝", len(chunks) - 1)]:
    chunk = chunks[idx]
    print(f"\n--- {label} 청크 (#{idx}, {len(chunk.page_content)}자, page_label={chunk.metadata.get('page_label')}) ---")
    print(chunk.page_content[:300])