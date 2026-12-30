# SafarAI: AI Travel Planner using MCP, FastAPI and n8n

## Purpose
Planning a trip usually means switching between weather sites, currency converters and notes. SafarAI lets a user ask one AI agent, which uses tools to fetch live data and take actions. It demonstrates how AI agents interact with external services through the Model Context Protocol (MCP) and REST APIs.

## Features
- AI chat planner (Gemini) that chooses and calls tools, and shows which ones it used
- 7-day weather forecast for a city
- Live currency conversion
- Destination recommendations from a nearest-neighbours ML model (scikit-learn, on a small illustrative dataset)
- Save and view trip plans

## Architecture
React website -> FastAPI (REST API, MCP client, AI agent) -> MCP server (stdio) -> n8n webhooks or the ML model -> Open-Meteo, ExchangeRate-API, n8n Data Table

| MCP tool | What it calls |
|---|---|
| get_weather | n8n POST /webhook/travel/weather |
| convert_currency | n8n POST /webhook/travel/currency |
| save_trip | n8n POST /webhook/travel/trips/save |
| list_trips | n8n GET /webhook/travel/trips |
| recommend_destinations | Python ML model |

## How it works
The user sends a message to FastAPI. FastAPI starts an MCP session, lists the tools and passes them to Gemini. When Gemini requests a tool, the MCP client runs it on the MCP server, returns the result to Gemini, and repeats until Gemini writes its answer.

## Run the backend
    cd backend
    pip install -r requirements.txt
    export GEMINI_API_KEY=your_key
    uvicorn app:app --reload
API docs: http://localhost:8000/docs

## Deploy the backend (Render web service)
- Root directory: backend
- Build command: pip install -r requirements.txt
- Start command: uvicorn app:app --host 0.0.0.0 --port $PORT
- Environment variable: GEMINI_API_KEY

## Limitations
The n8n webhooks and API have no authentication, so this is a classroom demo and should not hold personal data.

## Links
- GitHub: (add)
- Live website: (add)
- Backend API docs: (add)
