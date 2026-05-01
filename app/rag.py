"""RAG 파이프라인 빌드"""
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import (COLLECTION_NAME, EMBEDDING_MODEL, LLM_MODEL,
                        LLM_TEMPERATURE, PERSIST_PATH, RETRIEVER_TOP_K)
from app.prompts import QA_PROMPT


def format_docs(docs):
    """검색된 문서들을 LLM 컨텍스트용 문자열로 합침"""
    formatted = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page_label", "?")
        formatted.append(f"[발췌 {i} | page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_retriever():
    """ChromaDB 기반 retriever 생성"""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_PATH,
    )
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_TOP_K}), vectorstore


def build_chain(retriever):
    """LCEL 기반 RAG 체인 구성: 질문 → 검색 → 프롬프트 → LLM → 답변"""
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    prompt = ChatPromptTemplate.from_template(QA_PROMPT)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain