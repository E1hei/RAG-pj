# Search API
虑到节约大家的时间和平台成本, 在 Task 2、3、4 中，大家也可以选择使用我们提供的检索 API，进一步探索 RAG 流程的优化。
API 的使用方式可参考相关说明文档，如有问题请及时联系我。

另外大家尽量使用post方法，以batch形式来调用api，提高整体LLM和检索的交互效率

### Health Check

```bash
curl http://47.101.185.34:25020/health
```

Expected response:

```json
{"status":"healthy"}
```

### Root

```bash
curl http://47.101.185.34:25020/
```

### Search with GET

```bash
curl "http://47.101.185.34:25020/search?query=What%20is%20the%20capital%20of%20France%3F&top_k=3"
```

Parameters:

- `query`: search text
- `top_k`: number of results to return, default `10`

### Search with POST

```bash
curl -X POST http://47.101.185.34:25020/search   -H "Content-Type: application/json"   -d '{
    "queries": [
      "What is the capital of France?",
      "When was Barack Obama born?"
    ],
    "top_k": 3
  }'
```

Request body:

```json
{
  "queries": ["question 1", "question 2"],
  "top_k": 3
}
```

## Response Format

Example:

```json
{
  "query_results": [
    {
      "query": "What is the capital of France?",
      "results": [
        {
          "score": 0.6583,
          "document": {
            "id": "5166438",
            "contents": "Paris ...",
            "title": "Paris",
            "wikipedia_id": "22989"
          }
        }
      ]
    }
  ],
  "total_time": 2.50,
  "search_time": 0.03
}
```

Fields:

- `query_results`: retrieval results for each query
- `score`: similarity score
- `document`: matched KILT corpus document
- `total_time`: total request time including query embedding
- `search_time`: FAISS retrieval time only

## Python Example

```python
import requests

url = "http://47.101.185.34:25020/search"
payload = {
    "queries": [
        "What is the capital of France?",
        "When was Barack Obama born?"
    ],
    "top_k": 3,
}

resp = requests.post(url, json=payload, timeout=600)
print(resp.status_code)
print(resp.json())
```

## Notes

- This is a retrieval API, not a final-answer API.

