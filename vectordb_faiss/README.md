# VectorDB FAISS

Микросервис для векторного поиска (similarity search) на базе FAISS.  
Поддерживает blue/green версионирование индексов для обновлений без простоя.

## Возможности

- **Cosine Similarity** через L2-нормализацию + inner product
- **Два namespace**: `user` и `dish` с независимыми индексами
- **Blue/Green версионирование**: сборка новой версии параллельно с обслуживанием запросов
- **Атомарное переключение** версий
- **Персистентность**: индексы сохраняются на диск
- **Hot-reload**: автоматическая перезагрузка при изменении активной версии

## Установка

### Требования

- Python 3.11+
- pip

### Установка зависимостей

```bash
cd vectordb_faiss
pip install -r requirements.txt
```

### Переменные окружения (опционально)

| Переменная | Описание | По умолчанию |
|------------|----------|--------------|
| `VECTORDB_DATA_DIR` | Директория для данных | `./data` |
| `VECTORDB_DIM` | Размерность векторов | `768` (для Sentence-Transformers) |
| `VECTORDB_DEFAULT_TOP_K` | Top-K по умолчанию | `20` |
| `VECTORDB_ACTIVE_POLL_SECONDS` | Интервал проверки версий | `3` |
| `VECTORDB_LOG_LEVEL` | Уровень логирования | `INFO` |

## Запуск

### Development режим

```bash
cd vectordb_faiss
uvicorn app:app --reload --host 0.0.0.0 --port 8001
```

### Production режим

```bash
uvicorn app:app --host 0.0.0.0 --port 8001 --workers 4
```

После запуска:
- API доступен по адресу: http://localhost:8001
- Swagger UI: http://localhost:8001/docs
- ReDoc: http://localhost:8001/redoc

> **Примечание:** Порт 8001 используется, чтобы не конфликтовать с Backend API на порту 8000.

## API Endpoints

### Health Check

```bash
curl http://localhost:8001/health
```

Ответ:
```json
{"status": "ok"}
```

### Список версий

```bash
curl http://localhost:8001/v1/dish/versions
```

Ответ:
```json
{
  "namespace": "dish",
  "active_version": "v0",
  "versions": ["v0", "v2025-12-27"]
}
```

### Сборка индекса

Создаёт новую версию индекса. **Не активирует её автоматически.**

```bash
curl -X POST http://localhost:8001/v1/dish/build/v0 \
  -H "Content-Type: application/json" \
  -d '{
    "dim": 100,
    "metric": "cosine",
    "index_type": "flat_ip",
    "items": [
      {
        "id": 1,
        "vector": [0.1, 0.2, 0.3, ... ],
        "metadata": {"name": "Борщ", "category": "soup"}
      },
      {
        "id": 2,
        "vector": [0.4, 0.5, 0.6, ... ],
        "metadata": {"name": "Пельмени", "category": "main"}
      }
    ]
  }'
```

Ответ:
```json
{
  "namespace": "dish",
  "version": "v0",
  "dim": 100,
  "count_indexed": 2,
  "index_path": "data/dish/v0/index.faiss",
  "meta_path": "data/dish/v0/meta.jsonl"
}
```

### Активация версии

```bash
curl -X POST http://localhost:8001/v1/dish/activate/v0
```

Ответ:
```json
{
  "namespace": "dish",
  "active_version": "v0"
}
```

### Поиск похожих

```bash
curl -X POST http://localhost:8001/v1/dish/search \
  -H "Content-Type: application/json" \
  -d '{
    "query_vector": [0.15, 0.25, 0.35, ... ],
    "top_k": 10,
    "return_metadata": true
  }'
```

Ответ:
```json
{
  "namespace": "dish",
  "active_version": "v0",
  "top_k": 10,
  "results": [
    {"id": 1, "score": 0.9521, "metadata": {"name": "Борщ", "category": "soup"}},
    {"id": 2, "score": 0.8734, "metadata": {"name": "Пельмени", "category": "main"}}
  ]
}
```

## Полный пример (с генерацией векторов)

```bash
# 1. Генерируем тестовые данные с помощью Python
python -c "
import json
import random

items = []
for i in range(100):
    vector = [random.random() for _ in range(100)]
    items.append({
        'id': i + 1,
        'vector': vector,
        'metadata': {'name': f'Dish {i+1}', 'idx': i}
    })

request = {
    'dim': 100,
    'metric': 'cosine',
    'index_type': 'flat_ip',
    'items': items
}

print(json.dumps(request))
" > /tmp/build_request.json

# 2. Собираем индекс
curl -X POST http://localhost:8001/v1/dish/build/v0 \
  -H "Content-Type: application/json" \
  -d @/tmp/build_request.json

# 3. Активируем версию
curl -X POST http://localhost:8001/v1/dish/activate/v0

# 4. Генерируем query vector и ищем
python -c "
import json
import random
query = {'query_vector': [random.random() for _ in range(100)], 'top_k': 5, 'return_metadata': True}
print(json.dumps(query))
" > /tmp/search_request.json

curl -X POST http://localhost:8001/v1/dish/search \
  -H "Content-Type: application/json" \
  -d @/tmp/search_request.json
```

## Blue/Green обновление индекса

### Сценарий: ежедневное обновление user-индекса

```bash
# 1. Сборка новой версии (параллельно с обслуживанием запросов на старой)
curl -X POST http://localhost:8001/v1/user/build/v2025-12-27 \
  -H "Content-Type: application/json" \
  -d @new_user_embeddings.json

# 2. Проверяем, что версия создана
curl http://localhost:8001/v1/user/versions
# {"namespace":"user","active_version":"v2025-12-26","versions":["v2025-12-26","v2025-12-27"]}

# 3. Атомарно переключаемся на новую версию
curl -X POST http://localhost:8001/v1/user/activate/v2025-12-27

# 4. Если что-то пошло не так — откат
curl -X POST http://localhost:8001/v1/user/activate/v2025-12-26
```

## Структура файлов

```
./data/
├── dish/
│   ├── active.txt          # Содержит "v0"
│   ├── v0/
│   │   ├── index.faiss     # FAISS индекс
│   │   └── meta.jsonl      # Метаданные (JSON Lines)
│   └── v2025-12-27/
│       ├── index.faiss
│       └── meta.jsonl
└── user/
    ├── active.txt
    └── v0/
        ├── index.faiss
        └── meta.jsonl
```

### Формат meta.jsonl

```json
{"id": 1, "namespace": "dish", "version": "v0", "metadata": {"name": "Борщ"}}
{"id": 2, "namespace": "dish", "version": "v0", "metadata": {"name": "Пельмени"}}
```

## Особенности реализации

### Cosine Similarity через Inner Product

1. Все векторы L2-нормализуются при добавлении в индекс
2. Query-векторы L2-нормализуются перед поиском
3. FAISS `IndexFlatIP` возвращает inner product
4. Для L2-нормализованных векторов: `inner_product = cosine_similarity`

### Атомарное переключение версий

1. Записываем новую версию в `active.txt.tmp`
2. `os.replace(tmp, active.txt)` — атомарная операция
3. Фоновый процесс обнаруживает изменение и перезагружает индекс

### Блокировки

- **File lock**: предотвращает параллельную сборку одной версии
- **RW lock**: защищает индекс при перезагрузке (множество readers OR один writer)

## Рекомендации для продакшена

1. **dish_index**: обновлять по мере добавления блюд (раз в неделю)
2. **user_index**: ежедневно (nightly build), blue/green переключение
3. Добавить мониторинг (Prometheus metrics)
4. Настроить health check в оркестраторе
5. Бэкапить `./data/` директорию

## Лицензия

MIT

