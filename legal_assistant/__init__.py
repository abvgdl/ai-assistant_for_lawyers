"""Публичный интерфейс приложения."""

from config import ModelSettings
from llm import ModelClient
from .chunking import ChunkingConfig
from .corpus import Corpus
from .service import LegalAssistant

__all__ = ["ChunkingConfig", "Corpus", "LegalAssistant", "ModelClient", "ModelSettings"]
