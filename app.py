import json
import base64
from pathlib import Path

import boto3
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.bedrock import BedrockConverseModel

app = FastAPI(title="Pokemon Mood Generator")

Path("generated_images").mkdir(exist_ok=True)
app.mount("/images", StaticFiles(directory="generated_images"), name="images")


# --- Data Models ---

class PokemonImageResult(BaseModel):
    pokemon_name: str
    pokemon_type: str
    image_path: str


class MoodRequest(BaseModel):
    mood: str


class PokemonResponse(BaseModel):
    pokemon_name: str
    pokemon_type: str
    image_url: str | None = None


# --- Generation Agent (mirrors image.py) ---

bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

generation_agent = Agent(
    BedrockConverseModel("amazon.nova-lite-v1:0"),
    instructions=(
        "The User Gives me a description. "
        "Choose a pokemon-like concept that fits. "
        "Then call the generate_pokemon_image tool. "
        "Return pokemon_name, pokemon_type, and image_path."
    ),
    output_type=PokemonImageResult,
)


@generation_agent.tool_plain
def generate_pokemon_image(pokemon_name: str, pokemon_type: str, mood: str) -> str:
    prompt = (
        f"A polished creature illustration inspired by a Pokemon concept. "
        f"Name: {pokemon_name}. "
        f"Element type: {pokemon_type}. "
        f"Mood: {mood}. "
        f"Dynamic pose, colorful fantasy creature art, detailed background, "
        f"professional digital illustration."
    )

    body = {
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {"text": prompt},
        "imageGenerationConfig": {
            "numberOfImages": 1,
            "height": 1024,
            "width": 1024,
            "quality": "standard",
        },
    }

    response = bedrock.invoke_model(
        modelId="amazon.nova-canvas-v1:0",
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )

    result = json.loads(response["body"].read())
    image_b64 = result["images"][0]

    out_dir = Path("generated_images")
    out_dir.mkdir(exist_ok=True)
    filename = f"{pokemon_name.lower()}_{pokemon_type.lower()}.png"
    output_path = out_dir / filename

    with open(output_path, "wb") as f:
        f.write(base64.b64decode(image_b64))

    return str(output_path)


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("templates/index.html") as f:
        return f.read()


@app.post("/api/generate", response_model=PokemonResponse)
async def generate_pokemon(request: MoodRequest):
    if not request.mood.strip():
        raise HTTPException(status_code=400, detail="Mood cannot be empty.")

    try:
        result = await generation_agent.run(request.mood)
        data = result.output
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    image_url = f"/images/{Path(data.image_path).name}" if data.image_path else None
    return PokemonResponse(
        pokemon_name=data.pokemon_name,
        pokemon_type=data.pokemon_type,
        image_url=image_url,
    )
