"""
Factory tạo LLM và Embeddings cho 5 providers: openai, mistral, anthropic, ollama, openrouter.

Embeddings: Tất cả provider dùng chung HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2).
           Model chạy local, không cần API key.

Cách dùng:
    from utils.llm_factory import get_llm, get_embeddings

    llm        = get_llm()            # dùng PROVIDER từ .env
    embeddings = get_embeddings()     # dùng HuggingFaceEmbeddings (local)

    llm_mistral = get_llm("mistral")  # chỉ định provider cụ thể
"""
from pathlib import Path

sys_path_parent = str(Path(__file__).parent.parent)
import sys
if sys_path_parent not in sys.path:
    sys.path.insert(0, sys_path_parent)

import config


# ── Default HuggingFace embedding model (local, no API key needed) ─────────
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_llm(provider: str = None, temperature: float = 0.0):
    """
    Trả về BaseChatModel tương ứng với provider được chọn.

    Args:
        provider    : "openai" | "mistral" | "anthropic" | "ollama" | "openrouter"
                      Mặc định: đọc PROVIDER từ .env (config.PROVIDER)
        temperature : độ ngẫu nhiên (0.0 = tất định, 1.0 = sáng tạo)

    Returns:
        BaseChatModel instance sẵn sàng sử dụng

    Raises:
        ValueError nếu provider không hợp lệ
        ImportError nếu package tương ứng chưa được cài đặt
    """
    provider = (provider or config.PROVIDER).lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        kwargs = {
            "model": config.OPENAI_MODEL,
            "api_key": config.OPENAI_API_KEY,
            "temperature": temperature,
        }
        if config.OPENAI_BASE_URL:
            kwargs["base_url"] = config.OPENAI_BASE_URL
        return ChatOpenAI(**kwargs)

    elif provider in ("mistral",):
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(
            model=config.MISTRAL_MODEL,
            temperature=temperature,
        )

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.ANTHROPIC_MODEL,
            api_key=config.ANTHROPIC_API_KEY,
            temperature=temperature,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=temperature,
        )

    elif provider == "openrouter":
        # OpenRouter dùng OpenAI-compatible API
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.OPENROUTER_MODEL,
            api_key=config.OPENROUTER_API_KEY,
            base_url=config.OPENROUTER_BASE_URL,
            temperature=temperature,
        )

    else:
        raise ValueError(
            f"Provider không hợp lệ: '{provider}'. "
            "Chọn một trong: openai, mistral, anthropic, ollama, openrouter"
        )


def get_embeddings(provider: str = None, model_name: str = None):
    """
    Trả về HuggingFaceEmbeddings instance (local, không cần API key).

    Tất cả provider dùng chung sentence-transformers/all-MiniLM-L6-v2.
    Model chạy hoàn toàn local — lần đầu chạy sẽ tự động download weights.

    Args:
        provider   : được chấp nhận nhưng không ảnh hưởng kết quả (embedding dùng chung)
        model_name : tên model HuggingFace (mặc định: sentence-transformers/all-MiniLM-L6-v2)

    Returns:
        HuggingFaceEmbeddings instance sẵn sàng sử dụng
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    _model = model_name or HF_EMBEDDING_MODEL
    print(f"[INFO] Dùng HuggingFace embedding model: {_model}")
    return HuggingFaceEmbeddings(model_name=_model)
