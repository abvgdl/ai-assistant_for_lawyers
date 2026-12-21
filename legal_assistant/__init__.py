"""Публичный интерфейс приложения."""

from config import ModelSettings
from llm import ModelClient
from .chunking import ChunkingConfig
from .corpus import Corpus
from .retrievers import RetrievalConfig, Retriever
from .service import LegalAssistant

__all__ = ["Retriever", "RetrievalConfig", "ChunkingConfig", "Corpus", "LegalAssistant", "ModelClient", "ModelSettings"]
