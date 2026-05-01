"""FastAPI 애플리케이션 진입점"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.rag import build_chain, build_retriever
from app.schemas import AskRequest, AskResponse, SourceInfo

# 전역 상태 (lifespan에서 초기화)
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 시 RAG 파이프라인 1회 로드"""
    print("🚀 RAG 파이프라인 초기화 중...")

    retriever, vectorstore = build_retriever()
    chain = build_chain(retriever)

    state["retriever"] = retriever
    state["chain"] = chain
    state["vector_count"] = vectorstore._collection.count()

    print(f"✅ 초기화 완료 ({state['vector_count']}개 벡터 로드)")
    yield
    state.clear()


app = FastAPI(
    title="KB손해보험 약관 챗봇 API",
    description="RAG 기반 약관 Q&A. POST /ask로 질문하세요.",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {
        "service": "KB손해보험 약관 챗봇",
        "vector_count": state.get("vector_count", 0),
        "docs": "/docs",
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        docs = state["retriever"].invoke(req.question)
        sources = [
            SourceInfo(
                page=doc.metadata.get("page_label", "?"),
                preview=doc.page_content[:200].replace("\n", " "),
            )
            for doc in docs
        ]
        answer = state["chain"].invoke(req.question)
        return AskResponse(question=req.question, answer=answer, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))