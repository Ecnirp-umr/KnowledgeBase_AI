# KnowledgeBase_AI
(Groq + ChromaDB + FastAPI)

## Setup
```bash
py -3.12 -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirement.txt
copy .env.example .env           # Windows  (Linux/Mac: cp .env.example .env)
```
Open `.env` and set:
- `GROQ_API_KEY` (create one at https://console.groq.com/keys)
- `GROQ_MODEL` (a model ID your account can use, e.g. `openai/gpt-oss-20b`)

## Run
```bash
uvicorn app.main:app --reload
```
Swagger UI: http://localhost:8123/docs

## Use
```bash
curl -F "file=@sample.pdf" http://localhost:8123/upload
curl -X POST http://localhost:8123/ask -H "Content-Type: application/json" -d "{\"question\": \"What is the refund policy?\"}"
curl http://localhost:8123/health
```

## Test
```bash
pytest -q
```


flowchart LR
    A["Upload PDF or TXT"] --> B["Chunk with Text Splitter"]
    B --> C["Embed with MiniLM"]
    C --> D["Store in ChromaDB"]
    E["User Question"] --> F["Embed Question"]
    F --> G["Retrieve Top-k Chunks"]
    D --> G
    G --> H{"Any chunk score gte threshold"}
    H -->|"Yes"| I["Groq LLM answers from context"]
    H -->|"No"| J["Fallback: I don't know"]
