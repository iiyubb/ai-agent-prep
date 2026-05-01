"""애플리케이션 설정"""
from dotenv import load_dotenv

load_dotenv()

PERSIST_PATH = "data/chroma_db"
COLLECTION_NAME = "kb_driver_insurance"
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"
LLM_MODEL = "gemini-2.5-flash"
RETRIEVER_TOP_K = 3
LLM_TEMPERATURE = 0