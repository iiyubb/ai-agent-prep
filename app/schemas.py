"""API 요청/응답 스키마"""
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, description="사용자 질문")


class SourceInfo(BaseModel):
    page: str = Field(..., description="약관 페이지 번호")
    preview: str = Field(..., description="해당 청크 앞 200자 미리보기")


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceInfo]