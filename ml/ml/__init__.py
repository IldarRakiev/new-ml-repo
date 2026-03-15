# ml/ml/__init__.py
"""
ML модуль для рекомендательной системы Kitchen-OS.

Содержит:
- text_builders: функции для построения текстов из данных блюд и пользователей
- embedding_model: обёртка над Sentence-Transformers для генерации эмбеддингов
- user_embedding: взвешенное построение эмбеддингов пользователя
"""

from .text_builders import (
    macro_tokens,
    dish_to_rich_text,
    user_static_to_text,
    user_dynamic_to_text,
    user_behavior_to_text,
    build_user_text,
)

from .embedding_model import EmbeddingModel

from .user_embedding import (
    DEFAULT_WEIGHTS,
    DEFAULT_WEIGHTS_NO_QUERY,
    BEHAVIORAL_EVENT_WEIGHTS,
    BEHAVIORAL_LIMITS,
    build_user_embedding,
    build_weighted_behavioral_text,
    build_user_embedding_from_data,
)

__all__ = [
    # Text builders
    "macro_tokens",
    "dish_to_rich_text",
    "user_static_to_text",
    "user_dynamic_to_text",
    "user_behavior_to_text",
    "build_user_text",
    # Embedding model
    "EmbeddingModel",
    # User embedding (weighted)
    "DEFAULT_WEIGHTS",
    "DEFAULT_WEIGHTS_NO_QUERY",
    "BEHAVIORAL_EVENT_WEIGHTS",
    "BEHAVIORAL_LIMITS",
    "build_user_embedding",
    "build_weighted_behavioral_text",
    "build_user_embedding_from_data",
]

