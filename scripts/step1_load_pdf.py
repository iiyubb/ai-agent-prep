from langchain_community.document_loaders import PyPDFLoader

PDF_PATH = "data/kb_driver.pdf"

loader = PyPDFLoader(PDF_PATH)
pages = loader.load()

print(f"총 페이지 수: {len(pages)}")
total_chars = sum(len(p.page_content) for p in pages)
print(f"총 글자 수: {total_chars: ,}")
print(f"페이지 당 평균 글자 수: {total_chars // len(pages): ,}")

print("\n" + "=" * 50)
print("1페이지 샘플 (처음 500자)")
print("=" * 50)
print(pages[0].page_content[:500])

mid = len(pages)//2
print("\n" + "=" * 50)
print(f"{mid} 페이지 샘플 (처음 500자)")
print("=" * 50)
print(pages[mid].page_content[:500])

print("\n" + "=" * 50)
print("메타데이터 예시")
print("=" * 50)
print(pages[0].metadata)