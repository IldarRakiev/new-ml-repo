# ml/ml/text_builders.py
"""
Модуль для построения текстовых представлений блюд и пользователей
для последующего преобразования в эмбеддинги.
"""
from typing import Any
from datetime import date


# ============================================
# MACRO TOKENS - категоризация нутриентов
# ============================================

def macro_tokens(kcal: float, p: float, f: float, c: float) -> list[str]:
    """Генерация токенов на основе макронутриентов."""
    tokens = []

    # protein
    if p >= 40:
        tokens.append("VERY_HIGH_PROTEIN")
    elif p >= 25:
        tokens.append("HIGH_PROTEIN")
    elif p >= 15:
        tokens.append("MEDIUM_PROTEIN")
    else:
        tokens.append("LOW_PROTEIN")

    # fat
    if f >= 30:
        tokens.append("HIGH_FAT")
    elif f >= 15:
        tokens.append("MEDIUM_FAT")
    else:
        tokens.append("LOW_FAT")

    # carbs
    if c >= 50:
        tokens.append("HIGH_CARB")
    elif c >= 25:
        tokens.append("MEDIUM_CARB")
    else:
        tokens.append("LOW_CARB")

    # Dominant macro
    total = max(p + f + c, 1e-6)
    pr = p / total
    cr = c / total
    fr = f / total

    if pr >= cr and pr >= fr:
        tokens.append("PROTEIN_DOMINANT")
    elif cr >= pr and cr >= fr:
        tokens.append("CARB_DOMINANT")
    else:
        tokens.append("FAT_DOMINANT")

    # Calorie category
    if kcal < 300:
        tokens.append("LOW_CALORIE")
    elif kcal < 600:
        tokens.append("MEDIUM_CALORIE")
    else:
        tokens.append("HIGH_CALORIE")

    return tokens


# ============================================
# DISH TEXT BUILDER
# ============================================

def dish_to_rich_text(dish: dict, tags: list[str] | None = None) -> str:
    """
    Преобразует блюдо в rich text для эмбеддинга.
    
    Args:
        dish: словарь с полями id, name, short_description, recipe_text,
              kcal_per_100g, protein_g_per_100g, fat_g_per_100g, carbs_g_per_100g, fiber_g_per_100g
        tags: список строковых тегов (если есть dish_tags)
    
    Returns:
        Строка с текстовым описанием блюда
    
    Пример вывода:
        DISH_NAME: Куриная грудка с овощами
        DESCRIPTION: Легкое диетическое блюдо
        NUTRITION: 350 kcal, 45g protein, 8g fat, 15g carbs, 5g fiber
        MACRO_TAGS: HIGH_PROTEIN LOW_FAT LOW_CARB PROTEIN_DOMINANT MEDIUM_CALORIE
        TAGS: диетическое птица
    """
    name = dish.get("name") or ""
    desc = dish.get("short_description") or ""
    recipe = dish.get("recipe_text") or ""

    # Support both old and new field names
    kcal = float(dish.get("kcal_per_100g") or dish.get("kcal_per_portion") or 0)
    p = float(dish.get("protein_g_per_100g") or dish.get("protein_g") or 0)
    f = float(dish.get("fat_g_per_100g") or dish.get("fat_g") or 0)
    c = float(dish.get("carbs_g_per_100g") or dish.get("carbs_g") or 0)
    fiber = float(dish.get("fiber_g_per_100g") or dish.get("fiber_g") or 0)

    tokens = macro_tokens(kcal, p, f, c)

    parts = [
        f"DISH_NAME: {name}",
        f"DESCRIPTION: {desc}",
        f"NUTRITION: {kcal:.0f} kcal, {p:.0f}g protein, {f:.0f}g fat, {c:.0f}g carbs, {fiber:.0f}g fiber",
        "MACRO_TAGS: " + " ".join(tokens),
    ]

    if tags:
        parts.append("TAGS: " + " ".join(tags))

    # recipe_text может быть длинным — ограничиваем
    if recipe:
        parts.append("RECIPE_BRIEF: " + recipe[:400])

    return "\n".join(parts)


# ============================================
# USER STATIC TEXT BUILDER
# ============================================

def user_static_to_text(
    profile: dict | None,
    allergens: list[dict] | None,
    habits: dict | None,
) -> str:
    """
    Статический профиль пользователя (меняется редко).
    
    Args:
        profile: UserProfile данные (goal_type, activity_level, has_diabetes, etc.)
        allergens: список UserAllergen записей
        habits: UserHabits данные
    
    Returns:
        Текстовое представление статического профиля
    """
    parts = ["USER STATIC PROFILE:"]
    
    if profile:
        # Goal
        goal = profile.get("goal_type")
        if goal:
            goal_text = {
                "lose": "GOAL: WEIGHT LOSS",
                "keep": "GOAL: MAINTAIN WEIGHT",
                "gain": "GOAL: WEIGHT GAIN",
            }.get(goal, f"GOAL: {goal.upper()}")
            parts.append(goal_text)
        
        # Activity
        activity = profile.get("activity_level")
        if activity:
            parts.append(f"ACTIVITY: {activity.upper()}")
        
        # Medical conditions
        conditions = []
        if profile.get("has_diabetes"):
            conditions.append("DIABETES")
        if profile.get("other_conditions"):
            conditions.append(profile["other_conditions"].upper())
        if conditions:
            parts.append("MEDICAL: " + ", ".join(conditions))
        
        # Budget
        price_level = profile.get("price_level")
        if price_level:
            parts.append(f"BUDGET: {price_level.upper()}")
    
    # Allergens
    if allergens:
        allergen_names = [a.get("allergen_name", "").upper() for a in allergens if a.get("allergen_name")]
        if allergen_names:
            parts.append("ALLERGIES: " + ", ".join(f"NO {a}" for a in allergen_names))
    
    # Habits
    if habits:
        habit_parts = []
        if habits.get("smoking"):
            habit_parts.append("SMOKER")
        if habits.get("alcohol") and habits.get("alcohol") != "none":
            habit_parts.append(f"ALCOHOL_{habits['alcohol'].upper()}")
        if habits.get("caffeine") and habits.get("caffeine") != "none":
            habit_parts.append(f"CAFFEINE_{habits['caffeine'].upper()}")
        if habit_parts:
            parts.append("HABITS: " + ", ".join(habit_parts))
    
    return "\n".join(parts)


# ============================================
# USER DYNAMIC TEXT BUILDER
# ============================================

def user_dynamic_to_text(
    daily_targets: dict | None,
    day_stats: dict | None,
    meal_time: str | None = None,
) -> str:
    """
    Динамический профиль пользователя (меняется в течение дня).
    
    Args:
        daily_targets: UserDailyTargets данные (kcal_target, protein_target_g, etc.)
        day_stats: UserDayStats данные (kcal_consumed, protein_g consumed today, etc.)
        meal_time: тип приёма пищи ('breakfast', 'lunch', 'dinner', 'snack')
    
    Returns:
        Текстовое представление динамического состояния
    """
    parts = ["TODAY STATUS:"]
    
    # Потреблено сегодня
    if day_stats:
        consumed_kcal = int(day_stats.get("kcal_consumed") or 0)
        consumed_p = float(day_stats.get("protein_g") or 0)
        consumed_f = float(day_stats.get("fat_g") or 0)
        consumed_c = float(day_stats.get("carbs_g") or 0)
        parts.append(
            f"CONSUMED TODAY: {consumed_kcal} kcal, {consumed_p:.0f}g protein, "
            f"{consumed_f:.0f}g fat, {consumed_c:.0f}g carbs"
        )
    
    # Остаток от целей
    if daily_targets and day_stats:
        target_kcal = int(daily_targets.get("kcal_target") or 2000)
        target_p = float(daily_targets.get("protein_target_g") or 100)
        target_f = float(daily_targets.get("fat_target_g") or 65)
        target_c = float(daily_targets.get("carbs_target_g") or 250)
        
        consumed_kcal = int(day_stats.get("kcal_consumed") or 0)
        consumed_p = float(day_stats.get("protein_g") or 0)
        consumed_f = float(day_stats.get("fat_g") or 0)
        consumed_c = float(day_stats.get("carbs_g") or 0)
        
        remaining_kcal = max(0, target_kcal - consumed_kcal)
        remaining_p = max(0, target_p - consumed_p)
        remaining_f = max(0, target_f - consumed_f)
        remaining_c = max(0, target_c - consumed_c)
        
        parts.append(
            f"REMAINING: {remaining_kcal} kcal, {remaining_p:.0f}g protein, "
            f"{remaining_f:.0f}g fat, {remaining_c:.0f}g carbs"
        )
        
        # Что нужно больше всего
        needs = []
        p_ratio = remaining_p / max(target_p, 1)
        f_ratio = remaining_f / max(target_f, 1)
        c_ratio = remaining_c / max(target_c, 1)
        
        if p_ratio > 0.5:
            needs.append("NEEDS_PROTEIN")
        if c_ratio > 0.5:
            needs.append("NEEDS_CARBS")
        if f_ratio > 0.5:
            needs.append("NEEDS_FAT")
        if remaining_kcal < 300:
            needs.append("LOW_CALORIES_LEFT")
        
        if needs:
            parts.append("NEEDS: " + " ".join(needs))
    
    # Время приёма пищи
    if meal_time:
        meal_text = {
            "breakfast": "MEAL_TIME: BREAKFAST - looking for energizing start",
            "lunch": "MEAL_TIME: LUNCH - main meal of the day",
            "dinner": "MEAL_TIME: DINNER - lighter evening meal",
            "snack": "MEAL_TIME: SNACK - quick light bite",
        }.get(meal_time.lower(), f"MEAL_TIME: {meal_time.upper()}")
        parts.append(meal_text)
    
    return "\n".join(parts)


# ============================================
# USER BEHAVIORAL TEXT BUILDER
# ============================================

def user_behavior_to_text(
    recent_views: list[dict] | None = None,
    recent_orders: list[dict] | None = None,
    favorites: list[dict] | None = None,
    top_tags: list[str] | None = None,
) -> str:
    """
    Поведенческий профиль пользователя (история взаимодействий).
    
    Args:
        recent_views: список недавно просмотренных блюд [{"name": "...", "dish_id": ...}, ...]
        recent_orders: список недавно заказанных блюд
        favorites: список избранных блюд
        top_tags: наиболее частые теги в истории
    
    Returns:
        Текстовое представление поведенческого профиля
    """
    parts = ["USER BEHAVIOR:"]
    
    # Недавние просмотры
    if recent_views:
        names = [v.get("name", "") for v in recent_views[:10] if v.get("name")]
        if names:
            parts.append("RECENTLY VIEWED: " + ", ".join(names))
    
    # Недавние заказы
    if recent_orders:
        names = [o.get("name", "") for o in recent_orders[:10] if o.get("name")]
        if names:
            parts.append("RECENTLY ORDERED: " + ", ".join(names))
    
    # Избранное
    if favorites:
        names = [f.get("name", "") for f in favorites[:10] if f.get("name")]
        if names:
            parts.append("FAVORITES: " + ", ".join(names))
    
    # Популярные теги
    if top_tags:
        parts.append("PREFERRED TAGS: " + ", ".join(top_tags[:10]))
    
    return "\n".join(parts)


# ============================================
# FULL USER EMBEDDING TEXT
# ============================================

def build_user_text(
    profile: dict | None = None,
    allergens: list[dict] | None = None,
    habits: dict | None = None,
    daily_targets: dict | None = None,
    day_stats: dict | None = None,
    meal_time: str | None = None,
    recent_views: list[dict] | None = None,
    recent_orders: list[dict] | None = None,
    favorites: list[dict] | None = None,
    top_tags: list[str] | None = None,
    query: str | None = None,
) -> str:
    """
    Объединённый текст пользователя для построения эмбеддинга.
    
    Комбинирует:
    1. Статический профиль (цели, аллергии, медицинские ограничения)
    2. Динамическое состояние (остаток калорий/макросов на сегодня)
    3. Поведенческий профиль (что смотрел, заказывал, лайкал)
    4. Текущий запрос пользователя
    
    Returns:
        Полный текст для эмбеддинга
    """
    sections = []
    
    # 1. Static
    static_text = user_static_to_text(profile, allergens, habits)
    if static_text and static_text != "USER STATIC PROFILE:":
        sections.append(static_text)
    
    # 2. Dynamic
    dynamic_text = user_dynamic_to_text(daily_targets, day_stats, meal_time)
    if dynamic_text and dynamic_text != "TODAY STATUS:":
        sections.append(dynamic_text)
    
    # 3. Behavioral
    behavior_text = user_behavior_to_text(recent_views, recent_orders, favorites, top_tags)
    if behavior_text and behavior_text != "USER BEHAVIOR:":
        sections.append(behavior_text)
    
    # 4. Current query
    if query:
        sections.append(f"USER WANTS: {query}")
    
    return "\n\n".join(sections)
