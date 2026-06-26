import importlib
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _install_mistral_stub():
    module = types.ModuleType("langchain_mistralai")

    class DummyChatMistralAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module.ChatMistralAI = DummyChatMistralAI
    sys.modules["langchain_mistralai"] = module
    return DummyChatMistralAI


def _install_hf_embeddings_stub():
    module = types.ModuleType("langchain_huggingface")

    class DummyHuggingFaceEmbeddings:
        def __init__(self, model_name=None, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs

        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text):
            return [0.1, 0.2]

    module.HuggingFaceEmbeddings = DummyHuggingFaceEmbeddings
    sys.modules["langchain_huggingface"] = module
    return DummyHuggingFaceEmbeddings


def _reload_factory():
    sys.modules.pop("config", None)
    sys.modules.pop("utils.llm_factory", None)
    config = importlib.import_module("config")
    llm_factory = importlib.import_module("utils.llm_factory")
    return config, llm_factory


class TestLlmFactory(unittest.TestCase):
    def test_config_uses_mistral_env_names(self):
        _install_mistral_stub()
        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "test-mistral-key",
                "MISTRAL_MODEL": "mistral-medium-latest",
            },
            clear=False,
        ):
            config, _ = _reload_factory()

            self.assertEqual(config.MISTRAL_API_KEY, "test-mistral-key")
            self.assertEqual(config.MISTRAL_MODEL, "mistral-medium-latest")

    def test_mistral_llm_routes_correctly(self):
        DummyChatMistralAI = _install_mistral_stub()
        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "test-mistral-key",
                "MISTRAL_MODEL": "mistral-medium-latest",
            },
            clear=False,
        ):
            _, llm_factory = _reload_factory()

            llm = llm_factory.get_llm("mistral", temperature=0.25)
            self.assertIsInstance(llm, DummyChatMistralAI)
            self.assertEqual(llm.kwargs["model"], "mistral-medium-latest")
            self.assertEqual(llm.kwargs["temperature"], 0.25)

    def test_huggingface_embeddings_used_for_all_providers(self):
        """All providers should use HuggingFaceEmbeddings (local), no API key needed."""
        _install_mistral_stub()
        DummyHFE = _install_hf_embeddings_stub()
        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "test-mistral-key",
                "MISTRAL_MODEL": "mistral-medium-latest",
            },
            clear=False,
        ):
            _, llm_factory = _reload_factory()

            # Test default (mistral from env)
            embeddings = llm_factory.get_embeddings()
            self.assertIsInstance(embeddings, DummyHFE)
            self.assertEqual(embeddings.model_name, "sentence-transformers/all-MiniLM-L6-v2")

            # Test explicitly with provider="openai"
            embeddings_openai = llm_factory.get_embeddings("openai")
            self.assertIsInstance(embeddings_openai, DummyHFE)

            # Test explicitly with provider="mistral"
            embeddings_mistral = llm_factory.get_embeddings("mistral")
            self.assertIsInstance(embeddings_mistral, DummyHFE)

            # Test custom model name
            embeddings_custom = llm_factory.get_embeddings(model_name="custom/model")
            self.assertIsInstance(embeddings_custom, DummyHFE)
            self.assertEqual(embeddings_custom.model_name, "custom/model")


if __name__ == "__main__":
    unittest.main()
