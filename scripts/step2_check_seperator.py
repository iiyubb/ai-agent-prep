"""
실제 추출된 텍스트에 빈 줄(\n\n)이 얼마나 있는지 확인
- 빈 줄이 적으면 RecursiveCharacterTextSplitter가 줄바꿈(\n) 단위로 자르게 됨
- 그러면 '제2조 본문 중간'에서 잘릴 수 있음
"""
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/kb_driver.pdf")
pages = loader.load()

target_page = pages[256]
text = target_page.page_content

print(f"257페이지 (index 256) 글자 수: {len(text)}")
print(f"빈 줄(\\n\\n) 개수: {text.count(chr(10)+chr(10))}")
print(f"줄바꿈(\\n) 개수: {text.count(chr(10))}")

print("\n" + "=" * 60)
print("257페이지 원본 텍스트 (raw)")
print("=" * 60)
# repr로 출력하면 \n이 보임
print(repr(text[:1500]))

"""
결과
1. \n\n 이 별로 없음
2. \n 이 줄 끝마다 들어감 (문장이 끝나지 않아도 pdf에서 다음 줄로 넘어가면 \n 이 추가됨)
-> 너무 자주 잘려 의미가 깨진 청크가 만들어짐 -> 검색이 엉뚱한 결과를 가져옴
=> 단일 줄바꿈을 공백으로 치환함
"""