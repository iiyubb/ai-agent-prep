"""
STEP 6: Retrieval QA 체인 (CLI 테스트)
"""

import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PERSIST_PATH = 'data/chroma_db'
COLLECTION_NAME = 'kb_driver_insurance'
EMBEDDING_MODEL = 'jhgan/ko-sroberta-multitask'
LLM_MODEL = 'gemini-2.5-flash'

# 프롬프트: 약관 챗봇용
PROMPT_TEMPLATE = """당신은 KB손해보험 운전자보험 약관 챗봇입니다.
아래 [약관 발췌]만을 근거로 사용자 질문에 답하세요.
약관에 없는 내용은 "약관에서 확인되지 않습니다"라고 답하고 추측하지 마세요.

[약관 발췌]
{context}

[질문]
{question}

[답변 규칙]
- 한국어로 답변
- 약관 조항 번호가 있으면 인용
- 답변은 3~5문장으로 간결하게
"""

def format_docs(docs):
    """ 검색된 문서들을 LLM 컨텍스트용 문자열로 합침 """
    formatted = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page_label", "?")
        formatted.append(f"[발췌 {i} | page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)

def main():
    # 1. 임베딩 + Vectorstore
    print("임베딩 모델 로드...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_PATH
    )
    print(f"    {vectorstore._collection.count()}개 벡터 로드")
    
    # 2. Retriever 설정 (상위 3개 검색) 
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 3. LLM 설정
    print(f"\n LLM 로드: {LLM_MODEL}")
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0
    )
    
    # 4. 체인 구성: 질문 -> 검색 -> 프롬프트 -> LLM -> 답변
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # 5. 테스트 질문
    test_queries = [
        "보험금을 받을 수 없는 경우는 어떤 경우인가요?",
        "청약을 철회하려면 며칠 이내에 해야 하나요?",
        "음주운전 사고도 보장되나요?",
        "보험금 청구할 때 어떤 서류가 필요한가요?"
    ]
    
    for query in test_queries:
        print("\n" + "=" * 70)
        print(f"? {query}")
        print("=" * 70)

        # 검색된 문서도 따로 보여줌 (출처 표시용)
        retrieved_docs = retriever.invoke(query)
        sources = [doc.metadata.get("page_label", "?") for doc in retrieved_docs]
        
        # LLM 답변
        answer = chain.invoke(query)
        
        
        print(f"\n답변: \n{answer}")
        print(f"\n참고 페이지: {', '.join(sources)}")
        

if __name__ == "__main__":
    main()