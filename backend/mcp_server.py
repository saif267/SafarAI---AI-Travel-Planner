"""MCP server: the travel tools. Most call n8n REST webhooks; one runs a small ML model."""
import os
import httpx
from mcp.server.fastmcp import FastMCP
from sklearn.neighbors import NearestNeighbors

N8N = os.getenv("N8N_BASE_URL", "https://dsfdfhkjfd.app.n8n.cloud/webhook")
mcp = FastMCP("travel-planner")

def call_n8n(method: str, path: str, body: dict | None = None) -> dict:
    r = httpx.request(method, f"{N8N}/{path}", json=body, timeout=30)
    if r.status_code == 404:
        return {"error": "Not found. Check the city name and that the n8n workflow is published."}
    r.raise_for_status()
    return r.json()

@mcp.tool()
def get_weather(city: str) -> dict:
    """Daily weather forecast for a city."""
    return call_n8n("POST", "travel/weather", {"city": city})

@mcp.tool()
def convert_currency(amount: float, from_currency: str = "USD", to_currency: str = "PKR") -> dict:
    """Convert money between currencies using live rates."""
    return call_n8n("POST", "travel/currency", {"amount": amount, "from": from_currency, "to": to_currency})

@mcp.tool()
def save_trip(destination: str, days: int, budget: float, plan: str,
              traveller: str = "guest", currency: str = "PKR") -> dict:
    """Save a trip plan. Use only when the user asks to save."""
    return call_n8n("POST", "travel/trips/save", {"traveller": traveller, "destination": destination,
                    "days": days, "budget": budget, "currency": currency, "plan": plan})

@mcp.tool()
def list_trips() -> dict:
    """List recently saved trips."""
    return call_n8n("GET", "travel/trips")

# Illustrative sample data: name, mountains, beach, history, adventure (0-10), cost per day (PKR)
PLACES = [
    ("Hunza", 10, 0, 6, 8, 12000), ("Skardu", 10, 1, 4, 9, 13000), ("Swat", 8, 0, 6, 6, 8000),
    ("Murree", 6, 0, 3, 3, 7000), ("Lahore", 0, 0, 10, 3, 9000), ("Karachi", 0, 8, 6, 3, 10000),
    ("Gwadar", 2, 10, 3, 5, 11000), ("Multan", 0, 0, 9, 2, 6000), ("Naran", 9, 0, 2, 7, 9000),
    ("Kumrat", 9, 0, 1, 9, 8000),
]

@mcp.tool()
def recommend_destinations(mountains: int, beach: int, history: int, adventure: int,
                           budget_per_day: float) -> dict:
    """ML recommendation (nearest neighbours). Interests are 0-10, budget is PKR per day."""
    X = [[m, b, h, a, cost / 1500] for _, m, b, h, a, cost in PLACES]
    model = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(X)
    dist, idx = model.kneighbors([[mountains, beach, history, adventure, budget_per_day / 1500]])
    return {"recommendations": [
        {"destination": PLACES[i][0], "cost_per_day_pkr": PLACES[i][5],
         "match_percent": round(100 / (1 + d / 10))}
        for d, i in zip(dist[0], idx[0])]}

if __name__ == "__main__":
    mcp.run()  # stdio transport
