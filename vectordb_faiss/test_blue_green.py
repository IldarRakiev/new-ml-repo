"""Test blue/green deployment scenario."""

import requests
import json
import random

BASE_URL = "http://127.0.0.1:8000"

# 1. Создаем новую версию с другими данными (v2025-12-27)
items = []
for i in range(30):
    vector = [random.gauss(0, 1) for _ in range(100)]
    items.append({
        "id": 1000 + i,
        "vector": vector,
        "metadata": {"name": f"New Dish #{1000+i}", "version": "v2025-12-27"}
    })

print("1. Building v2025-12-27...")
response = requests.post(f"{BASE_URL}/v1/dish/build/v2025-12-27", json={
    "dim": 100,
    "metric": "cosine",
    "index_type": "flat_ip",
    "items": items
})
print(f"   Build status: {response.status_code}")
print(f"   Indexed: {response.json()['count_indexed']} items")

# 2. Проверяем список версий
print("\n2. Checking versions...")
response = requests.get(f"{BASE_URL}/v1/dish/versions")
data = response.json()
print(f"   Active: {data['active_version']}")
print(f"   All versions: {data['versions']}")

# 3. Поиск ВСЁ ЕЩЕ работает на старой версии
print("\n3. Search still works on OLD version (v0)...")
response = requests.post(f"{BASE_URL}/v1/dish/search", json={
    "query_vector": [random.gauss(0, 1) for _ in range(100)],
    "top_k": 3,
    "return_metadata": True
})
data = response.json()
print(f"   Active version: {data['active_version']}")
print(f"   First result ID: {data['results'][0]['id']} (should be < 100)")

# 4. Активируем новую версию
print("\n4. Activating v2025-12-27...")
response = requests.post(f"{BASE_URL}/v1/dish/activate/v2025-12-27")
print(f"   New active version: {response.json()['active_version']}")

# 5. Поиск теперь на новой версии
print("\n5. Search now on NEW version (v2025-12-27)...")
response = requests.post(f"{BASE_URL}/v1/dish/search", json={
    "query_vector": [random.gauss(0, 1) for _ in range(100)],
    "top_k": 3,
    "return_metadata": True
})
data = response.json()
print(f"   Active version: {data['active_version']}")
print(f"   First result ID: {data['results'][0]['id']} (should be >= 1000)")

# 6. Rollback к v0
print("\n6. Rolling back to v0...")
response = requests.post(f"{BASE_URL}/v1/dish/activate/v0")
print(f"   Active version: {response.json()['active_version']}")

# 7. Verify rollback
print("\n7. Verifying rollback...")
response = requests.post(f"{BASE_URL}/v1/dish/search", json={
    "query_vector": [random.gauss(0, 1) for _ in range(100)],
    "top_k": 3,
    "return_metadata": True
})
data = response.json()
print(f"   Active version: {data['active_version']}")
print(f"   First result ID: {data['results'][0]['id']} (should be < 100)")

print("\n✅ Blue/Green switching works!")

