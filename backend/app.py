"""FastAPI backend. It is the MCP client and hosts the Gemini agent."""
import json, os, sys
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

SERVER = StdioServerParameters(command=sys.executable,
                               args=[str(Path(__file__).with_name("mcp_server.py"))],
                               env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
SYSTEM = ("You are a travel planning assistant. Use the tools for weather, currency, "
          "recommendations and saved trips; never invent their results. Costs from the "
          "recommender are sample estimates. Give short day-by-day plans.")

app = FastAPI(title="AI Travel Planner (MCP + FastAPI)")
@app.middleware("http")
async def show_errors(request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        while getattr(e, "exceptions", None):  # unwrap grouped async errors
            e = e.exceptions[0]
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        return JSONResponse({"detail": f"{type(e).__name__}: {e}"[:500]}, status_code=502)

app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])

@asynccontextmanager
async def mcp_session():
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session

def unpack(result):
    text = "".join(getattr(c, "text", "") for c in result.content)
    if result.isError:
        return {"error": text}
    try:
        return json.loads(text)
    except ValueError:
        return {"result": text}

async def run_tool(name: str, args: dict):
    async with mcp_session() as s:
        data = unpack(await s.call_tool(name, args))
    if "error" in data:
        raise HTTPException(502, data["error"])
    return data

class Weather(BaseModel):
    city: str = Field(min_length=2, max_length=80)

class Currency(BaseModel):
    amount: float = Field(gt=0)
    from_currency: str = "USD"
    to_currency: str = "PKR"

class Preferences(BaseModel):
    mountains: int = Field(ge=0, le=10)
    beach: int = Field(ge=0, le=10)
    history: int = Field(ge=0, le=10)
    adventure: int = Field(ge=0, le=10)
    budget_per_day: float = Field(gt=0)

class Trip(BaseModel):
    traveller: str = "guest"
    destination: str = Field(min_length=2, max_length=80)
    days: int = Field(ge=1, le=30)
    budget: float = Field(ge=0)
    currency: str = "PKR"
    plan: str = Field(max_length=4000)

class Message(BaseModel):
    role: str
    text: str = Field(max_length=4000)

class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[Message] = Field(default_factory=list, max_length=20)

@app.get("/")
def home():
    return {"name": "SafarAI API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/api/tools")
async def tools():
    async with mcp_session() as s:
        listed = await s.list_tools()
    return {"tools": [{"name": t.name, "description": t.description} for t in listed.tools]}

@app.post("/api/weather")
async def weather(body: Weather):
    return await run_tool("get_weather", body.model_dump())

@app.post("/api/currency")
async def currency(body: Currency):
    return await run_tool("convert_currency", body.model_dump())

@app.post("/api/recommend")
async def recommend(body: Preferences):
    return await run_tool("recommend_destinations", body.model_dump())

@app.get("/api/trips")
async def trips():
    return await run_tool("list_trips", {})

@app.post("/api/trips")
async def save(body: Trip):
    return await run_tool("save_trip", body.model_dump())

@app.post("/api/chat")
async def chat(body: Chat):
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(500, "GEMINI_API_KEY is not set on the server")
    client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))
    contents = [types.Content(role="user" if m.role == "user" else "model",
                              parts=[types.Part(text=m.text)]) for m in body.history]
    contents.append(types.Content(role="user", parts=[types.Part(text=body.message)]))
    used = []
    async with mcp_session() as s:
        listed = await s.list_tools()
        config = types.GenerateContentConfig(system_instruction=SYSTEM, tools=[types.Tool(
            function_declarations=[types.FunctionDeclaration(
                name=t.name, description=t.description,
                parameters_json_schema=t.inputSchema) for t in listed.tools])])
        for _ in range(6):  # limit on agent steps
            reply = await client.aio.models.generate_content(model=MODEL, contents=contents, config=config)
            if not reply.function_calls:
                return {"reply": reply.text or "", "tools_used": used}
            contents.append(reply.candidates[0].content)
            parts = []
            for call in reply.function_calls:
                result = unpack(await s.call_tool(call.name, dict(call.args or {})))
                used.append({"name": call.name, "args": dict(call.args or {})})
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response=result)))
            contents.append(types.Content(role="user", parts=parts))
    return {"reply": "I could not finish that. Please try a simpler request.", "tools_used": used}