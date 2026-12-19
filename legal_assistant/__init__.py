"""Публичный интерфейс приложения."""

from config import ModelSettings
from llm import ModelClient
from .corpus import Corpus
from .service import LegalAssistant

__all__ = ["Corpus", "LegalAssistant", "ModelClient", "ModelSettings"]
