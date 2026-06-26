"""
Bước 1 — RAG Pipeline với LangSmith Tracing
=============================================
NHIỆM VỤ:
  1. Tải knowledge base, chia chunks, index với FAISS
  2. Xây dựng RAG chain: retriever → prompt → LLM → output parser
  3. Trang trí hàm query với @traceable để LangSmith ghi lại mỗi lần gọi
  4. Chạy 50 câu hỏi → tạo ≥ 50 traces trên LangSmith

DELIVERABLE: Mở https://smith.langchain.com → project của bạn → xác nhận ≥ 50 traces.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ⚠️ QUAN TRỌNG: Import config TRƯỚC KHI import bất kỳ thư viện LangChain nào.
# config.py tự động đặt LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY, ... vào os.environ
import config

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langsmith import traceable

from utils.llm_factory import get_llm, get_embeddings
from utils.data_loader import load_knowledge_base, split_text, build_vectorstore
from qa_pairs import QA_PAIRS


# ── 1. RAG Prompt Template (module-level) ─────────────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Bạn là trợ lý AI hữu ích. Chỉ dùng context sau để trả lời.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


# ── 2. Thiết lập Vectorstore ───────────────────────────────────────────────
def setup_vectorstore():
    """
    Tải knowledge base, chia chunks và tạo FAISS vectorstore.
    """
    # Khởi tạo embeddings từ factory (HuggingFace local)
    embeddings = get_embeddings()

    # Đọc nội dung knowledge base
    text = load_knowledge_base()

    # Chia text thành chunks với chunk_size=500, chunk_overlap=50
    chunks = split_text(text, chunk_size=500, chunk_overlap=50)
    print(f"[INFO] Da chia thanh {len(chunks)} chunks")

    # Tạo FAISS vectorstore và trả về
    vectorstore = build_vectorstore(chunks, embeddings)
    return vectorstore


# ── 3. Build RAG Chain ─────────────────────────────────────────────────────
def build_rag_chain(vectorstore):
    """
    Xây dựng LCEL RAG chain theo cấu trúc pipe:
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    """
    llm = get_llm()

    # Tạo retriever từ vectorstore, lấy k=3 tài liệu gần nhất
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Định nghĩa hàm format_docs để ghép page_content của các docs thành 1 chuỗi
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Xây dựng LCEL chain dùng pipe operator
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain


# ── 4. Hàm Query có LangSmith Tracing (module-level) ──────────────────────
@traceable(name="rag-query", tags=["rag", "step1"])
def ask(chain, question: str) -> str:
    """
    Chạy RAG chain với một câu hỏi.
    Decorator @traceable sẽ gửi mỗi lần gọi lên LangSmith như một trace riêng.
    """
    return chain.invoke(question)


# ── 5. Main ────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Step 1: LangSmith RAG Pipeline")
    print("=" * 60)

    if not config.validate():
        sys.exit(1)

    try:
        # Gọi setup_vectorstore() để tạo vectorstore
        vectorstore = setup_vectorstore()

        # Gọi build_rag_chain(vectorstore) để nhận chain
        chain = build_rag_chain(vectorstore)

        # Lặp qua tất cả QA_PAIRS, gọi ask(), in câu hỏi và câu trả lời
        for i, qa_pair in enumerate(QA_PAIRS, 1):
            answer = ask(chain, qa_pair["question"])
            print(f"[{i:02d}/{len(QA_PAIRS)}] Q: {qa_pair['question'][:60]}")
            print(f"       A: {str(answer)[:100]}\n")

        print(f"\n✅ {len(QA_PAIRS)} traces đã gửi lên LangSmith project '{config.LANGSMITH_PROJECT}'")
        print("   Mở https://smith.langchain.com để xem traces.")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nPossible solutions:")
        print("1. If you're using OpenAI and got a quota error, try switching to Ollama (local):")
        print("   - Install Ollama from https://ollama.ai")
        print("   - Run: ollama pull llama3.1")
        print("   - Set PROVIDER=ollama in your .env file")
        print("2. Check your API keys in .env file")
        print("3. If using Ollama, ensure it's running (ollama serve)")


if __name__ == "__main__":
    main()
