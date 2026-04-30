"""
STEP 5: ChromaDB 검색 테스트

저장된 벡터 DB에 의미 기반 검색을 던져서 검색 품질을 확인함
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

PERSIST_PATH = 'data/chroma_db'
COLLECTION_NAME = 'kb_driver_insurance'
EMBEDDING_MODEL = 'jhgan/ko-sroberta-multitask'

# 테스트 질문
TEST_QUERIES = [
    "보험금을 받을 수 없는 경우는?",
    "청약 철회는 며칠 이내에 가능한가요?",
    "음주운전 사고도 보장되나요?",
    "보험금 청구할 떄 필요한 서류"
]

def main():
    # 1. 임베딩 모델 로드
    print("임베딩 모델 로드 중...")
    embeddings = HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # 2. 저장된 ChromaDB 연결
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_PATH
    )
    print(f"Chroma DB 연결 (총 {vectorstore._collection.count()}개 벡터\n)")
    
    # 3. 각 질문에 대해 상위 3개 검색
    for query in TEST_QUERIES:
        print("=" * 70)
        print(f"질문: {query}")
        print("=" * 70)
        
        # similarity_search_with_score: 유사도 점수 반환
        results = vectorstore.similarity_search_with_score(query, k=3)
        
        for rank, (doc, score) in enumerate(results, 1):
            page_label = doc.metadata.get("page_label", "?") # KeyError 방지용
            preview = doc.page_content[:200].replace("\n", " ")
            print(f"\n[{rank}위] 유사도 거리: {score:.4f} | page {page_label}")
            print(f"    {preview}...")
        print()
        
        
if __name__ == "__main__":
    main()