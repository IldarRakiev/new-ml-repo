# Kitchen-OS ML Module

Ядро рекомендательной системы для Kitchen-OS. Содержит функции для построения текстовых представлений и эмбеддингов.

## Установка

```bash
cd ml
pip install -e .
```

Или установить зависимости напрямую:

```bash
pip install sentence-transformers numpy
```

## Структура

```
ml/
├── ml/
│   ├── __init__.py          # Экспорты
│   ├── text_builders.py     # Преобразование данных → текст
│   ├── embedding_model.py   # Sentence-Transformers wrapper
│   └── user_embedding.py    # Взвешенные эмбеддинги пользователя
└── pyproject.toml           # Конфигурация пакета
```

## Модули

### 1. text_builders.py

Функции для преобразования структурированных данных в текст для эмбеддингов.

#### Блюда

```python
from ml import dish_to_rich_text

dish = {
    "name": "Куриная грудка с овощами",
    "short_description": "Легкое диетическое блюдо",
    "kcal_per_portion": 350,
    "protein_g": 45,
    "fat_g": 8,
    "carbs_g": 15,
    "fiber_g": 5,
}

text = dish_to_rich_text(dish, tags=["диетическое", "птица"])
print(text)
```

Вывод:
```
DISH_NAME: Куриная грудка с овощами
DESCRIPTION: Легкое диетическое блюдо
NUTRITION: 350 kcal, 45g protein, 8g fat, 15g carbs, 5g fiber
MACRO_TAGS: HIGH_PROTEIN LOW_FAT LOW_CARB PROTEIN_DOMINANT MEDIUM_CALORIE
TAGS: диетическое птица
```

#### Пользователи

```python
from ml import user_static_to_text, user_dynamic_to_text, user_behavior_to_text

# Статический профиль
static = user_static_to_text(
    profile={"goal_type": "lose", "has_diabetes": True, "price_level": "medium"},
    allergens=[{"allergen_name": "орехи"}, {"allergen_name": "морепродукты"}],
    habits={"smoking": False, "alcohol": "rare"},
)
# → "USER STATIC PROFILE:\nGOAL: WEIGHT LOSS\nMEDICAL: DIABETES\nBUDGET: MEDIUM\nALLERGIES: NO ОРЕХИ, NO МОРЕПРОДУКТЫ"

# Динамическое состояние
dynamic = user_dynamic_to_text(
    daily_targets={"kcal_target": 1800, "protein_target_g": 120},
    day_stats={"kcal_consumed": 1200, "protein_g": 80},
    meal_time="dinner",
)
# → "TODAY STATUS:\nCONSUMED TODAY: 1200 kcal, 80g protein...\nREMAINING: 600 kcal, 40g protein...\nMEAL_TIME: DINNER"

# Поведенческий профиль
behavioral = user_behavior_to_text(
    recent_views=[{"name": "Салат Цезарь"}],
    recent_orders=[{"name": "Куриная грудка"}, {"name": "Греческий салат"}],
    favorites=[{"name": "Омлет"}],
)
# → "USER BEHAVIOR:\nRECENTLY ORDERED: Куриная грудка, Греческий салат\nFAVORITES: Омлет\nRECENTLY VIEWED: Салат Цезарь"
```

### 2. embedding_model.py

Обёртка над Sentence-Transformers.

```python
from ml import EmbeddingModel

model = EmbeddingModel()  # Загружает paraphrase-multilingual-mpnet-base-v2

# Одиночный текст
texts = ["Куриная грудка с овощами на пару"]
embeddings = model.encode(texts)  # shape: (1, 768)

# Батч
texts = ["Блюдо 1", "Блюдо 2", "Блюдо 3"]
embeddings = model.encode(texts)  # shape: (3, 768)
```

**Особенности:**
- Модель: `paraphrase-multilingual-mpnet-base-v2` (768 dimensions)
- Автоматическая L2-нормализация (`normalize_embeddings=True`)
- Batch processing для эффективности

### 3. user_embedding.py

Взвешенное построение эмбеддингов пользователя.

```python
from ml import EmbeddingModel, build_user_embedding, build_user_embedding_from_data

model = EmbeddingModel()

# Вариант 1: Из готовых текстов
embedding = build_user_embedding(
    model=model,
    static_text="GOAL: WEIGHT LOSS. ALLERGIES: NO NUTS.",
    dynamic_text="REMAINING: 600 kcal, 40g protein.",
    behavioral_text="RECENTLY ORDERED: Куриная грудка.",
    query="высокобелковое на ужин",
)
# shape: (768,)

# Вариант 2: Полный пайплайн из сырых данных
embedding, debug_texts = build_user_embedding_from_data(
    model=model,
    profile={"goal_type": "lose", "has_diabetes": True},
    allergens=[{"allergen_name": "орехи"}],
    daily_targets={"kcal_target": 1800, "protein_target_g": 120},
    day_stats={"kcal_consumed": 1200, "protein_g": 80},
    meal_time="dinner",
    recent_orders=[{"name": "Куриная грудка"}],
    query="высокобелковое на ужин",
)

print(debug_texts["static"])   # Для отладки
print(debug_texts["dynamic"])
```

## Веса компонентов

### User Embedding

| Компонент | Вес | Описание |
|-----------|-----|----------|
| Static | 0.40 | Цель, аллергии, бюджет — фундамент |
| Dynamic | 0.25 | Остаток калорий, время приёма пищи |
| Behavioral | 0.15 | История (шумный сигнал) |
| Query | 0.20 | Прямое намерение пользователя |

Веса автоматически нормализуются, если какой-то компонент пустой.

### Behavioral Events

| Событие | Вес | Почему |
|---------|-----|--------|
| Order | 0.50 | Явное действие, деньги |
| Rating 4-5 | 0.25 | Осознанная оценка |
| Favorite | 0.15 | Интерес |
| View | 0.10 | Много шума, случайные клики |

## Macro Tokens

Функция `macro_tokens()` генерирует токены на основе нутриентов:

| Категория | Токены |
|-----------|--------|
| Protein | `LOW_PROTEIN`, `MEDIUM_PROTEIN`, `HIGH_PROTEIN`, `VERY_HIGH_PROTEIN` |
| Fat | `LOW_FAT`, `MEDIUM_FAT`, `HIGH_FAT` |
| Carbs | `LOW_CARB`, `MEDIUM_CARB`, `HIGH_CARB` |
| Dominant | `PROTEIN_DOMINANT`, `CARB_DOMINANT`, `FAT_DOMINANT` |
| Calories | `LOW_CALORIE`, `MEDIUM_CALORIE`, `HIGH_CALORIE` |

## Пример полного пайплайна

```python
from ml import EmbeddingModel, dish_to_rich_text, build_user_embedding_from_data
import numpy as np

# 1. Загружаем модель
model = EmbeddingModel()

# 2. Создаём эмбеддинг блюда
dish = {"name": "Куриная грудка", "kcal_per_portion": 350, "protein_g": 45, "fat_g": 8, "carbs_g": 15}
dish_text = dish_to_rich_text(dish, tags=["диетическое", "птица"])
dish_embedding = model.encode([dish_text])[0]  # (768,)

# 3. Создаём эмбеддинг пользователя
user_embedding, _ = build_user_embedding_from_data(
    model=model,
    profile={"goal_type": "lose"},
    daily_targets={"kcal_target": 1800, "protein_target_g": 120},
    day_stats={"kcal_consumed": 1200, "protein_g": 80},
    query="высокобелковое",
)

# 4. Считаем similarity (cosine = dot product для L2-normalized vectors)
similarity = np.dot(user_embedding, dish_embedding)
print(f"Similarity: {similarity:.4f}")
```

## API Reference

### Экспортируемые функции

```python
from ml import (
    # Text builders
    macro_tokens,
    dish_to_rich_text,
    user_static_to_text,
    user_dynamic_to_text,
    user_behavior_to_text,
    build_user_text,
    
    # Embedding model
    EmbeddingModel,
    
    # User embedding (weighted)
    DEFAULT_WEIGHTS,
    DEFAULT_WEIGHTS_NO_QUERY,
    BEHAVIORAL_EVENT_WEIGHTS,
    build_user_embedding,
    build_weighted_behavioral_text,
    build_user_embedding_from_data,
)
```

## Требования

- Python 3.10+
- sentence-transformers >= 2.2.2
- numpy >= 1.24

## Тестирование

```python
# Простой smoke test
from ml import EmbeddingModel, dish_to_rich_text

model = EmbeddingModel()
text = dish_to_rich_text({"name": "Test", "kcal_per_portion": 100, "protein_g": 10, "fat_g": 5, "carbs_g": 15})
emb = model.encode([text])

print(f"Shape: {emb.shape}")  # (1, 768)
print(f"Normalized: {np.linalg.norm(emb[0]):.4f}")  # ~1.0
```

