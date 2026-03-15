# ml/ml/user_embedding.py
"""
Модуль для построения взвешенных эмбеддингов пользователя.

Используем раздельное кодирование компонентов профиля с последующим
взвешенным усреднением для контролируемого влияния каждой части.
"""
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .embedding_model import EmbeddingModel


# ============================================
# DEFAULT WEIGHTS
# ============================================

DEFAULT_WEIGHTS = {
    "static": 0.25,      # goal, allergies, medical, budget — фундамент
    "dynamic": 0.15,     # остаток макросов, meal_time — текущий момент
    "behavioral": 0.25,  # история просмотров/заказов — шумный сигнал
    "query": 0.35,       # прямое намерение пользователя — приоритет при явном запросе
}

# Веса без query (перераспределяем)
DEFAULT_WEIGHTS_NO_QUERY = {
    "static": 0.40,
    "dynamic": 0.25,
    "behavioral": 0.35,
}

# Веса внутри behavioral компонента
# Orders в 3-5 раз важнее views (явное действие с деньгами)
BEHAVIORAL_EVENT_WEIGHTS = {
    "order": 0.55,       # заказал — самый сильный сигнал
    "rating_high": 0.20, # рейтинг 4-5 — осознанная оценка
    "favorite": 0.15,    # избранное — интерес
    "view": 0.10,        # просмотр — много шума, случайные клики
}

# Сколько элементов брать из каждой категории
BEHAVIORAL_LIMITS = {
    "order": 10,      # берём больше — важнее
    "rating_high": 7,
    "favorite": 5,
    "view": 3,        # берём меньше — шумный сигнал
}


# ============================================
# WEIGHTED USER EMBEDDING
# ============================================

def build_user_embedding(
    model: "EmbeddingModel",
    static_text: str,
    dynamic_text: str,
    behavioral_text: str,
    query: str | None = None,
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """
    Строит взвешенный эмбеддинг пользователя из компонентов профиля.
    
    Каждый компонент кодируется отдельно, затем эмбеддинги комбинируются
    с указанными весами. Это даёт контроль над влиянием каждой части.
    
    Args:
        model: EmbeddingModel для кодирования текстов
        static_text: статический профиль (goal, allergies, budget)
        dynamic_text: динамическое состояние (остаток калорий, meal_time)
        behavioral_text: поведенческий профиль (views, orders, favorites)
        query: текущий запрос пользователя (опционально)
        weights: кастомные веса {"static": 0.4, "dynamic": 0.25, ...}
    
    Returns:
        np.ndarray: L2-нормализованный эмбеддинг пользователя [768]
    
    Example:
        >>> emb = build_user_embedding(
        ...     model=model,
        ...     static_text="GOAL: WEIGHT LOSS. ALLERGIES: NO NUTS.",
        ...     dynamic_text="REMAINING: 600 kcal, 40g protein.",
        ...     behavioral_text="RECENTLY ORDERED: Куриная грудка.",
        ...     query="высокобелковое на ужин",
        ... )
        >>> emb.shape
        (768,)
    """
    # Определяем веса
    if query:
        w = weights or DEFAULT_WEIGHTS.copy()
    else:
        w = weights or DEFAULT_WEIGHTS_NO_QUERY.copy()
    
    # Собираем тексты для кодирования
    texts_to_encode = []
    weight_order = []
    
    # Static (всегда есть)
    if static_text and static_text.strip():
        texts_to_encode.append(static_text)
        weight_order.append(w.get("static", 0.4))
    
    # Dynamic (всегда есть)
    if dynamic_text and dynamic_text.strip():
        texts_to_encode.append(dynamic_text)
        weight_order.append(w.get("dynamic", 0.25))
    
    # Behavioral (может быть пустым для нового пользователя)
    if behavioral_text and behavioral_text.strip() and behavioral_text != "USER BEHAVIOR:":
        texts_to_encode.append(behavioral_text)
        weight_order.append(w.get("behavioral", 0.15))
    
    # Query (опционально)
    if query and query.strip():
        texts_to_encode.append(query)
        weight_order.append(w.get("query", 0.2))
    
    # Проверка на пустой ввод
    if not texts_to_encode:
        raise ValueError("At least one non-empty text component is required")
    
    # Нормализуем веса чтобы сумма = 1
    total_weight = sum(weight_order)
    weight_order = [w / total_weight for w in weight_order]
    
    # Кодируем все тексты за один вызов (батч)
    embeddings = model.encode(texts_to_encode)  # shape: (N, 768)
    
    # Взвешенное усреднение
    user_emb = np.zeros(embeddings.shape[1], dtype=np.float32)
    for i, weight in enumerate(weight_order):
        user_emb += weight * embeddings[i]
    
    # L2-нормализация финального вектора (для cosine similarity)
    norm = np.linalg.norm(user_emb)
    if norm > 0:
        user_emb = user_emb / norm
    
    return user_emb


# ============================================
# HELPER: BUILD WEIGHTED BEHAVIORAL TEXT
# ============================================

def build_weighted_behavioral_text(
    recent_views: list[dict] | None = None,
    recent_orders: list[dict] | None = None,
    high_ratings: list[dict] | None = None,  # ratings 4-5
    favorites: list[dict] | None = None,
    order_counts: dict[int, int] | None = None,  # dish_id -> count
) -> str:
    """
    Строит текст поведенческого профиля с УСИЛЕННЫМ влиянием заказов.
    
    Стратегия:
    - Orders: берём больше, упоминаем с эмфазой, повторяем частые
    - Ratings: осознанная оценка, важно
    - Favorites: интерес
    - Views: минимум, в конце (шумный сигнал)
    
    Args:
        recent_views: список просмотренных блюд
        recent_orders: список заказанных блюд (недавние)
        high_ratings: список блюд с рейтингом 4-5
        favorites: список избранных блюд
        order_counts: {dish_id: count} — сколько раз заказывали (для частотного усиления)
    
    Returns:
        Строка с поведенческим профилем
    """
    parts = ["USER BEHAVIOR:"]
    
    # 1. ЗАКАЗЫ — самый сильный сигнал (3x важнее views)
    # Стратегия: берём больше, упоминаем с эмфазой
    if recent_orders:
        order_limit = BEHAVIORAL_LIMITS.get("order", 10)
        names = []
        
        for o in recent_orders[:order_limit]:
            name = o.get("name", "")
            if not name:
                continue
            
            # Частотное усиление: если заказывали много раз — добавляем маркер
            dish_id = o.get("dish_id") or o.get("id")
            count = (order_counts or {}).get(dish_id, 1)
            
            if count >= 5:
                names.append(f"{name} (FREQUENT FAVORITE)")
            elif count >= 3:
                names.append(f"{name} (often ordered)")
            else:
                names.append(name)
        
        if names:
            # Эмфаза: ORDERED важнее чем VIEWED
            parts.append("STRONGLY PREFERS (ordered): " + ", ".join(names))
    
    # 2. Высокие рейтинги — осознанная оценка
    if high_ratings:
        rating_limit = BEHAVIORAL_LIMITS.get("rating_high", 7)
        names = [r.get("name", "") for r in high_ratings[:rating_limit] if r.get("name")]
        if names:
            parts.append("HIGHLY RATED BY USER: " + ", ".join(names))
    
    # 3. Избранное — интерес
    if favorites:
        fav_limit = BEHAVIORAL_LIMITS.get("favorite", 5)
        names = [f.get("name", "") for f in favorites[:fav_limit] if f.get("name")]
        if names:
            parts.append("SAVED TO FAVORITES: " + ", ".join(names))
    
    # 4. Просмотры — СЛАБЫЙ сигнал (меньше, в конце, с пометкой)
    if recent_views:
        view_limit = BEHAVIORAL_LIMITS.get("view", 3)
        names = [v.get("name", "") for v in recent_views[:view_limit] if v.get("name")]
        if names:
            parts.append("browsed (weak signal): " + ", ".join(names))
    
    return "\n".join(parts)


# ============================================
# FULL PIPELINE HELPER
# ============================================

def build_user_embedding_from_data(
    model: "EmbeddingModel",
    # Static data
    profile: dict | None = None,
    allergens: list[dict] | None = None,
    habits: dict | None = None,
    # Dynamic data
    daily_targets: dict | None = None,
    day_stats: dict | None = None,
    meal_time: str | None = None,
    # Behavioral data
    recent_views: list[dict] | None = None,
    recent_orders: list[dict] | None = None,
    high_ratings: list[dict] | None = None,
    favorites: list[dict] | None = None,
    order_counts: dict[int, int] | None = None,  # dish_id -> order count
    # Query
    query: str | None = None,
    # Weights
    weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, str]]:
    """
    Полный пайплайн: данные → тексты → взвешенный эмбеддинг.
    
    Удобная обёртка, которая:
    1. Строит текстовые представления из сырых данных
    2. Генерирует взвешенный эмбеддинг
    3. Возвращает также тексты для отладки
    
    Args:
        model: EmbeddingModel
        profile, allergens, habits: статические данные пользователя
        daily_targets, day_stats, meal_time: динамические данные
        recent_views, recent_orders, high_ratings, favorites: поведенческие данные
        query: текущий запрос
        weights: кастомные веса
    
    Returns:
        tuple: (embedding, {"static": "...", "dynamic": "...", "behavioral": "..."})
    """
    # Импортируем здесь чтобы избежать circular import
    from .text_builders import (
        user_static_to_text,
        user_dynamic_to_text,
    )
    
    # 1. Строим тексты
    static_text = user_static_to_text(profile, allergens, habits)
    dynamic_text = user_dynamic_to_text(daily_targets, day_stats, meal_time)
    behavioral_text = build_weighted_behavioral_text(
        recent_views=recent_views,
        recent_orders=recent_orders,
        high_ratings=high_ratings,
        favorites=favorites,
        order_counts=order_counts,
    )
    
    # 2. Строим эмбеддинг
    embedding = build_user_embedding(
        model=model,
        static_text=static_text,
        dynamic_text=dynamic_text,
        behavioral_text=behavioral_text,
        query=query,
        weights=weights,
    )
    
    # 3. Возвращаем эмбеддинг и тексты для отладки
    debug_texts = {
        "static": static_text,
        "dynamic": dynamic_text,
        "behavioral": behavioral_text,
        "query": query or "",
    }
    
    return embedding, debug_texts

