"""
STEP 7: FastAPI + RAG 챗봇 엔드포인트
"""

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_chroma import Chroma
from langchain_classic.schema import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field
from torch.cuda import temperature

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

# 전역 상태 (lifespan에서 초기화)
state = {}

# retriever가 반환한 Doc을 받아서 LLM이 읽을 문자열로 변환
def format_docs(docs):
    """ 검색된 문서들을 LLM 컨텍스트용 문자열로 합침 """
    formatted = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page_label", "?")
        formatted.append(f"[발췌 {i} | page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)

# 서버 시작 시 1회, 종료 시 1회 실행되는 함수 (초기화 1번만 하기 위해)
@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 시 1회 로드 - 매 요청마다 모델 다시 로드하면 응답 지연 큼"""
    print("RAG 파이프라인 초기화 중...")
    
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
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # (질문 임베딩 -> ChromaDB 검색 -> Doc 3개 반환)
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE) # 프롬프트 조립
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()} # 두 가지 일을 동시에
        | prompt
        | llm
        | StrOutputParser() # llm이 반환한 AIMessage 객체에서 텍스트만 뽑음
    )
    
    # 전역 변수 state에 보관해뒀다가 엔드포인트에서 꺼내 씀
    state["retriever"] = retriever
    state["chain"] = chain
    state["vector_count"] = vectorstore._collection.count()

    print(f"초기화 완료 ({state['vector_count']}개 벡터 로드)")
    yield # 서버가 요청을 받기 시작 (앞 코드는 시작 시, 뒤 코드는 종료 시)
    state.clear()

app = FastAPI(
    title = "KB손해보험 약관 챗봇 API",
    description = "RAG 기반 약관 Q&A, POST /ask로 질문하세요.",
    lifespan = lifespan
)

# ===== 요청 / 응답 스키마 =====
class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, description="사용자 질문")
    
class SourceInfo(BaseModel):
    page: str = Field(..., description="약관 페이지 번호")
    preview: str = Field(..., description="해당 청크 앞 200자 미리보기")
    
class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceInfo]
    
# ===== 엔드포인트 =====
@app.get("/")
def root():
    return {
        "service": "KB손해보험 약관 챗봇",
        "vector_count": state.get("vector_count", 0),
        "docs": "/docs"
    }
    
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        # 1. 검색 (출처 표시용으로 따로)
        docs = state["retriever"].invoke(req.question)
        sources = [
            SourceInfo(
                page = doc.metadata.get("page_label", "?"),
                preview = doc.page_content[:200].replace("\n", " ")
            )
            for doc in docs
        ]
        
        # 2. LLM 답변
        answer = state["chain"].invoke(req.question)
        
        return AskResponse(
            question = req.question,
            answer = answer,
            sources = sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))