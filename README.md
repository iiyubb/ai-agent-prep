# 보험 약관 RAG 챗봇

511페이지 분량의 보험 약관 PDF를 기반으로 사용자 질문에 답변하는 RAG(Retrieval-Augmented Generation) 챗봇입니다. 한국어 임베딩 모델과 Gemini LLM을 결합해 약관 조항을 근거로 답변하며, 출처 페이지를 함께 반환합니다.

## 주요 특징

- **출처 기반 답변**: 답변과 함께 근거 약관 페이지·청크를 반환해 환각(hallucination) 위험을 완화
- **데이터 전처리 의사결정**: 표지·목차 등 노이즈 페이지 24개를 식별·제거, 시각적 줄바꿈 정규화
- **검색 품질 검증**: 4종 질문에 대한 유사도 거리 측정으로 임베딩 모델 선택 근거 확보
- **LCEL 기반 체인**: LangChain Expression Language로 retriever → prompt → LLM 파이프라인 명시적 구성
- **모듈 분리**: PoC 단계지만 config / schemas / prompts / rag / main 책임 분리

## 기술 스택

| 영역 | 사용 기술 |
|---|---|
| Web Framework | FastAPI |
| LLM Orchestration | LangChain (LCEL) |
| Embedding Model | jhgan/ko-sroberta-multitask (HuggingFace) |
| Vector Store | ChromaDB (local persistent) |
| LLM | Gemini 2.0 Flash |
| PDF Parsing | PyPDFLoader |
| Validation | Pydantic v2 |

## 아키텍처

```
[보험 약관 PDF (511p)]
         ↓
[1. PyPDFLoader] ─ 페이지별 로드
         ↓
[2. 노이즈 제거 + 줄바꿈 정규화]
         ↓
[3. RecursiveCharacterTextSplitter] ─ chunk_size=800, overlap=100
         ↓
[4. ko-sroberta-multitask 임베딩] ─ 768차원
         ↓
[5. ChromaDB] ─ 로컬 영속 저장
         ↓
[6. Retriever] ─ 유사도 top-k 검색
         ↓
[7. Gemini 2.0 Flash] ─ 컨텍스트 + 프롬프트 → 답변
         ↓
[8. FastAPI /ask] ─ JSON 응답 (answer + sources)
```

## 프로젝트 구조

```
.
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI 앱, 엔드포인트
│   ├── config.py                   # 모델명, 경로, 하이퍼파라미터
│   ├── schemas.py                  # Pydantic 요청/응답 모델
│   ├── prompts.py                  # LLM 프롬프트 템플릿
│   └── rag.py                      # Retriever + Chain 빌더
├── scripts/
│   ├── step1_pdf_inspect.py        # PDF 구조·노이즈 분석
│   ├── step2_chunking.py           # 청킹 + 통계 측정
│   ├── step3_embed_and_store.py    # 임베딩 + ChromaDB 저장
│   └── step4_search_test.py        # 검색 품질 테스트
├── data/
│   ├── kb_driver.pdf               # 원본 PDF (gitignored)
│   └── chroma_db/                  # 벡터 저장소 (gitignored)
├── .env.example
├── requirements.txt
└── README.md
```

## 설치 및 실행

### 1. 환경 준비

```bash
git clone https://github.com/iiyubb/insurance-policy-rag-chatbot.git
cd insurance-policy-rag-chatbot

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일에 GOOGLE_API_KEY 입력
```

Gemini API 키는 [Google AI Studio](https://aistudio.google.com/apikey)에서 무료로 발급 가능합니다.

### 3. 데이터 준비 및 인덱싱

`data/` 디렉토리에 보험 약관 PDF를 `kb_driver.pdf` 이름으로 배치한 후:

```bash
python scripts/step3_embed_and_store.py
```

소요 시간: 약 30~60초 (CPU, 938청크 기준 약 28청크/초)

### 4. 서버 실행

```bash
uvicorn app.main:app --reload --port 8000
```

## API 사용

### Swagger UI

서버 실행 후 [http://localhost:8000/docs](http://localhost:8000/docs) 접속

### POST /ask

**Request**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "보험금을 받을 수 없는 경우는?"}'
```

**Response**
```json
{
  "question": "보험금을 받을 수 없는 경우는?",
  "answer": "약관 제3조에 따르면 다음 경우 보험금이 지급되지 않습니다...",
  "sources": [
    {
      "page": "293",
      "preview": "제3조(보험금을 지급하지 않는 사유) 회사는 다음 중..."
    }
  ]
}
```

## 데이터 전처리 의사결정 기록

| 결정 사항 | 근거 |
|---|---|
| 표지·목차·약관 가이드북 24페이지 제거 | 사용자 질문 답변에 무관, 검색 노이즈 유발 |
| 약관 요약서(18~64p) 보존 | 시각적 표 형태로 빠른 답변에 유용 |
| 시각적 줄바꿈 정규화 | PDF 추출 시 한 문장이 두 줄로 분리되어 의미 단위 손상 |
| 청크 사이즈 800자 | 페이지 평균 1,170자 대비 약간 작게 → 한 청크에 여러 조항 혼재 방지 |
| 청크 오버랩 100자 | 청크 경계 조항 단절 시 컨텍스트 복원용 (chunk_size의 ~12%) |

## 청킹 결과

- 원본 페이지: 511 → 노이즈 제거 후: 487
- 총 청크: 938개
- 평균 청크 사이즈: 600자
- 100자 미만 청크 비율: 1.6% (15개)

## 검색 품질 검증

테스트 질문 4종에 대한 1위 유사도 거리(낮을수록 유사):

| 질문 | 1위 거리 | 평가 |
|---|---|---|
| 보험금 청구 시 필요한 서류 | 0.359 | 우수 |
| 보험금을 받을 수 없는 경우 | 0.597 | 우수 (의미 매핑 성공) |
| 음주운전 사고 보장 여부 | 0.938 | 약함 (부정 의도 매칭 한계) |
| 청약 철회 며칠 이내 | 1.040 | 양호 (요약서 페이지 정확 매칭) |

**관찰**: 한국어 임베딩 모델이 "받을 수 없는 경우"라는 사용자 표현을 약관의 "지급하지 않는 사유"로 의미 매핑하는 데 성공. 키워드 검색이었다면 매칭 실패했을 케이스.

## 알려진 한계 및 개선 방향

### 현재 한계

1. **세로쓰기 헤더 잔존**: PDF 추출 결함으로 일부 청크에 `특\n별\n약\n관` 같은 세로 헤더 텍스트 포함. 검색 결과 영향은 제한적이나 임베딩 노이즈로 작용 여지 있음
2. **부정 의도 질문 약함**: "음주운전 사고도 보장되나요?" 같은 부정 의도(negation) 질문에서 의미 임베딩이 면책 조항을 정확히 매칭하지 못함
3. **단일 retriever**: 모든 질문에 같은 검색 전략 적용

### v2 개선 계획

- [ ] 세로쓰기 헤더 정규식 기반 제거
- [ ] 하이브리드 검색 (BM25 + dense embedding)
- [ ] Query rewriting (LLM으로 질문 의도 재작성 후 검색)
- [ ] Reranking 도입 (cross-encoder 기반)
- [ ] Tool Calling Agent 확장 (질문 유형별 도구 분기)

## Author

이유빈 ([@iiyubb](https://github.com/iiyubb))
- Email: iiyubb.dev@gmail.com

## License

개인 학습용 프로젝트입니다. 약관 PDF는 저작권자에게 귀속됩니다.