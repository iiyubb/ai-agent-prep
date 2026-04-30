"""
STEP 4: HuggingFace 임베딩 + ChromaDB 저장
"""

import time

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = 'data/kb_driver.pdf'
PERSIST_PATH = 'data/chroma_db'
COLLECTION_NAME = 'kb_driver_insurance'
EMBEDDING_MODEL = 'jhgan/ko-sroberta-multitask'

NOISE_RANGES = [(0,17), (64, 71)]

def is_noise_page(page_idx: int) -> bool:
    return any(start <= page_idx < end for start, end in NOISE_RANGES)
    

def normalize_pdf_text(text: str) -> str:
    text = text.replace("\n\n", "[[PARA]]")
    text = text.replace("\n", " ")
    text = text.replace("[[PARA]]", "\n\n")
    
    while "  " in text:
        text = text.replace("  ", " ")
    return text.strip()

def load_and_chunk():
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    pages_clean = [p for i, p in enumerate(pages) if not is_noise_page(i)]
    for page in pages_clean:
        page.page_content = normalize_pdf_text(page.page_content)
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", "。", " ", ""],
    )
    chunks = splitter.split_documents(pages_clean)
    return chunks


def main():
    # 1. 청크 준비
    print("청크 준비중...")
    chunks = load_and_chunk()
    print(f"    {len(chunks)}개 청크 준비 완료")
    
    # 2. 임베딩 모델 로드
    print(f"\n임베딩 모델 로드: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    print("모델 로드 완료")
    
    # 3. 임베딩 + ChromaDB 저장
    print(f"ChromaDB 저장 시작 (저장 위치: {PERSIST_PATH})")
    start = time.time()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_PATH
    )
    elapsed = time.time() - start
    print(f"저장 완료: {elapsed:.1f}초 ({len(chunks) / elapsed:.1f}) 청크/초")
    
    # 4. 저장 확인
    count = vectorstore._collection.count()
    print(f"\n ChromaDB에 저장된 벡터 수: {count}")
    
    
if __name__ == "__main__":
    main()