import os
import requests
import base64
import json
import ast
import re
from io import BytesIO
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from gtts import gTTS

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or os.getenv("HF_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
if not GROQ_MODEL:
    GROQ_MODEL = "openai/gpt-oss-120b"
CORS_ALLOW_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",")
    if origin.strip()
]
if not CORS_ALLOW_ORIGINS:
    CORS_ALLOW_ORIGINS = [
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
CORS_ALLOW_ORIGIN_REGEX = os.getenv("CORS_ALLOW_ORIGIN_REGEX", r"https://.*\.vercel\.app")

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_origin_regex=CORS_ALLOW_ORIGIN_REGEX,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Request schema
# --------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class UserInput(BaseModel):
    text: str
    category: str
    language: str = "en"
    history: Optional[List[ChatMessage]] = None


class RoutineInput(BaseModel):
    text: str
    language: str = "en"


class WeightPlanInput(BaseModel):
    age: int
    current_weight: float
    target_weight: float
    diet_type: Literal["vegetarian", "non-vegetarian", "both"]
    language: str = "en"

# --------------------------------------------------
# gTTS helpers
# --------------------------------------------------
def malayalam_tts(text: str) -> str:
    mp3_fp = BytesIO()
    tts = gTTS(text=text, lang="ml", slow=False)
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return base64.b64encode(mp3_fp.read()).decode("utf-8")


def english_tts(text: str) -> str:
    mp3_fp = BytesIO()
    tts = gTTS(text=text, lang="en", slow=False)
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return base64.b64encode(mp3_fp.read()).decode("utf-8")


def _groq_chat(
    messages: List[dict],
    temperature: float,
    max_tokens: int,
    response_format: Optional[dict] = None
) -> str:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GROQ_API_KEY in environment variables."
        )

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format

    try:
        r = requests.post(
            GROQ_API_URL,
            headers=headers,
            json=payload,
            timeout=60
        )
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Groq API request failed: {exc}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Unexpected response format from Groq API.") from exc


# Backward compatibility alias
_hf_chat = _groq_chat


def _looks_cut_off(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 20:
        return False
    enders = (".", "!", "?", "…", "।", "॥")
    return not t.endswith(enders)


def _trim_to_sentence_boundary(text: str, max_chars: int) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    chunk = t[:max_chars]
    boundaries = [chunk.rfind(p) for p in (".", "!", "?", "...", "\n")]
    cut = max(boundaries)
    if cut >= int(max_chars * 0.6):
        return chunk[:cut + 1].strip()
    space_cut = chunk.rfind(" ")
    if space_cut > 0:
        return chunk[:space_cut].strip()
    return chunk.strip()


def _trim_to_word_limit(text: str, max_words: int) -> str:
    t = (text or "").strip()
    if not t or max_words <= 0:
        return ""
    words = t.split()
    if len(words) <= max_words:
        return t
    chunk = " ".join(words[:max_words]).strip()
    boundaries = [chunk.rfind(p) for p in (".", "!", "?", "...", "\n")]
    cut = max(boundaries)
    if cut >= int(len(chunk) * 0.6):
        return chunk[:cut + 1].strip()
    return chunk.rstrip(",;:-").strip() + "."


def _complete_reply_with_retries(
    base_messages: List[dict],
    first_reply: str,
    language: str,
    retries: int = 2
) -> str:
    reply = (first_reply or "").strip()
    for _ in range(max(0, retries)):
        if not _looks_cut_off(reply):
            break
        continuation = _groq_chat(
            messages=[
                *base_messages,
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": (
                        "Continue exactly from the last word. "
                        "Do not restart. Finish the current thought in 1-2 sentences."
                    ),
                },
            ],
            temperature=0.2 if language == "ml" else 0.35,
            max_tokens=120
        )
        if not continuation:
            break
        reply = f"{reply} {continuation}".strip()
    return reply


def _parse_routine_json(raw: str, language: str) -> dict:
    cleaned = (raw or "").strip()
    if "```" in cleaned:
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start:end + 1]
    try:
        plan = json.loads(cleaned)
    except json.JSONDecodeError:
        # Tolerate common model JSON issues: trailing commas, smart quotes, and Python-style dict output.
        softened = cleaned.replace("“", "\"").replace("”", "\"").replace("’", "'")
        softened = re.sub(r",\s*([}\]])", r"\1", softened)
        try:
            plan = json.loads(softened)
        except json.JSONDecodeError:
            plan = ast.literal_eval(softened)
            if not isinstance(plan, dict):
                raise ValueError("routine output is not an object")
    cards = plan.get("cards", [])
    if not isinstance(cards, list) or not cards:
        raise ValueError("cards missing")

    normalized_cards = []
    for card in cards[:9]:
        if not isinstance(card, dict):
            continue
        normalized_cards.append({
            "slot": str(card.get("slot", "")).strip() or "Routine",
            "time": str(card.get("time", "")).strip() or "--:--",
            "task": str(card.get("task", "")).strip() or "",
            "notes": str(card.get("notes", "")).strip() or "",
            "corrected_from": str(card.get("corrected_from", "")).strip()
        })
    if not normalized_cards:
        raise ValueError("no valid cards")

    return {
        "title": str(plan.get("title", "")).strip() or "Healthy Daily Routine",
        "summary": str(plan.get("summary", "")).strip() or "A practical and sustainable routine.",
        "cards": normalized_cards,
        "language": language
    }


def generate_routine_plan(text: str, language: str) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GROQ_API_KEY in environment variables."
        )

    if language == "ml":
        system_prompt = """
You are a practical wellness coach.
Read the user's current routine and return a healthier, realistic daily schedule.
Return JSON only, no markdown.

IMPORTANT: Write title, summary, task, and notes in Malayalam language.

JSON schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot": "string", "time": "string", "task": "string", "notes": "string", "corrected_from": "string"}
  ]
}

Rules:
- 7 to 9 cards.
- Must include Wake Up, Breakfast, Lunch, Dinner, Sleep.
- Times must be realistic.
- Keep task/notes short and actionable.
- If the user gives an unhealthy time (example: breakfast at 4 PM), correct it to a healthy time.
- For each corrected card, set "corrected_from" to the original user time (example: "Breakfast: 4:00 PM").
"""
    else:
        system_prompt = """
You are a practical wellness coach.
Read the user's current routine and return a healthier, realistic daily schedule.
Return JSON only, no markdown.

JSON schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot": "string", "time": "string", "task": "string", "notes": "string", "corrected_from": "string"}
  ]
}

Rules:
- 7 to 9 cards.
- Must include Wake Up, Breakfast, Lunch, Dinner, Sleep.
- Times must be realistic.
- Keep task/notes short and actionable.
- If the user gives an unhealthy time (example: breakfast at 4 PM), correct it to a healthy time.
- For each corrected card, set "corrected_from" to the original user time (example: "Breakfast: 4:00 PM").
"""

    raw = _groq_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        temperature=0.35,
        max_tokens=900,
        response_format={"type": "json_object"}
    )

    try:
        return _parse_routine_json(raw, language)
    except (json.JSONDecodeError, ValueError, TypeError):
        repair_prompt = """
Return ONLY valid JSON matching this schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot": "string", "time": "string", "task": "string", "notes": "string", "corrected_from": "string"}
  ]
}
Do not include markdown fences or extra text.
"""
        repaired_raw = _groq_chat(
            messages=[
                {"role": "system", "content": repair_prompt},
                {"role": "user", "content": raw}
            ],
            temperature=0.1,
            max_tokens=900,
            response_format={"type": "json_object"}
        )
        try:
            return _parse_routine_json(repaired_raw, language)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            second_repair_prompt = """
You are a JSON formatter.
Convert the input into STRICT valid JSON only.
No prose, no markdown, no comments.
Use this exact schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot":"string","time":"string","task":"string","notes":"string","corrected_from":"string"}
  ]
}
Ensure cards length is between 7 and 9.
"""
            repaired_raw_2 = _groq_chat(
                messages=[
                    {"role": "system", "content": second_repair_prompt},
                    {"role": "user", "content": repaired_raw}
                ],
                temperature=0.0,
                max_tokens=900,
                response_format={"type": "json_object"}
            )
            try:
                return _parse_routine_json(repaired_raw_2, language)
            except (json.JSONDecodeError, ValueError, TypeError):
                sample = (repaired_raw_2 or repaired_raw or raw or "").strip().replace("\n", " ")
                sample = sample[:160]
                raise HTTPException(
                    status_code=502,
                    detail=f"Groq returned non-JSON routine output. Please retry. Sample: {sample}"
                ) from exc


def generate_weight_plan(
    age: int,
    current_weight: float,
    target_weight: float,
    diet_type: str,
    language: str
) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GROQ_API_KEY in environment variables."
        )

    if age < 10 or age > 100:
        raise HTTPException(status_code=400, detail="Age must be between 10 and 100.")
    if current_weight <= 20 or current_weight > 400:
        raise HTTPException(status_code=400, detail="Current weight looks invalid.")
    if target_weight <= 20 or target_weight > 400:
        raise HTTPException(status_code=400, detail="Target weight looks invalid.")
    if abs(target_weight - current_weight) < 0.5:
        raise HTTPException(status_code=400, detail="Target weight should differ from current weight.")
    if diet_type not in {"vegetarian", "non-vegetarian", "both"}:
        raise HTTPException(status_code=400, detail="Diet type must be vegetarian, non-vegetarian, or both.")

    if language == "ml":
        system_prompt = """
You are a practical weight-management coach.
Create a safe daily routine plan in JSON only.

IMPORTANT:
- Write title, summary, task, and notes in Malayalam.
- Respect diet type exactly as provided: vegetarian, non-vegetarian, or both.
- Do not include foods outside selected diet type.

JSON schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot":"string","time":"string","task":"string","notes":"string","corrected_from":"string"}
  ]
}

Rules:
- 7 to 9 cards.
- Include Wake Up, Breakfast, Lunch, Dinner, Sleep.
- Include hydration, movement, and one recovery card.
- Keep tasks short and practical.
- corrected_from should be empty string unless a correction is explicitly needed.
- Do not give medical diagnosis.
"""
    else:
        system_prompt = """
You are a practical weight-management coach.
Create a safe daily routine plan in JSON only.

IMPORTANT:
- Respect diet type exactly as provided: vegetarian, non-vegetarian, or both.
- Do not include foods outside selected diet type.

JSON schema:
{
  "title": "string",
  "summary": "string",
  "cards": [
    {"slot":"string","time":"string","task":"string","notes":"string","corrected_from":"string"}
  ]
}

Rules:
- 7 to 9 cards.
- Include Wake Up, Breakfast, Lunch, Dinner, Sleep.
- Include hydration, movement, and one recovery card.
- Keep tasks short and practical.
- corrected_from should be empty string unless a correction is explicitly needed.
- Do not give medical diagnosis.
"""

    user_payload = (
        f"Age: {age}\n"
        f"Current weight (kg): {current_weight}\n"
        f"Target weight (kg): {target_weight}\n"
        f"Diet type: {diet_type}\n"
        "Generate a practical daily plan to move safely toward target weight."
    )

    raw = _groq_chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        temperature=0.3,
        max_tokens=950,
        response_format={"type": "json_object"}
    )

    try:
        plan = _parse_routine_json(raw, language)
    except (json.JSONDecodeError, ValueError, TypeError):
        repaired = _groq_chat(
            messages=[
                {"role": "system", "content": "Return only valid JSON for the requested routine schema. No markdown."},
                {"role": "user", "content": raw}
            ],
            temperature=0.0,
            max_tokens=900,
            response_format={"type": "json_object"}
        )
        plan = _parse_routine_json(repaired, language)

    plan["meta"] = {
        "age": age,
        "current_weight": current_weight,
        "target_weight": target_weight,
        "diet_type": diet_type
    }
    return plan


# --------------------------------------------------
# Core response generator
# --------------------------------------------------
def generate_response(
    user_text: str,
    category: str,
    language: str,
    history: Optional[List[ChatMessage]] = None
) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Missing GROQ_API_KEY in environment variables."
        )

    # -----------------------------
    # Prompts
    # -----------------------------
    if language == "ml":
        system_prompt = f"""
നീ ഉപയോക്താവിന്റെ ഏറ്റവും അടുത്ത സുഹൃത്താണ്.
മറുപടി മലയാളത്തിൽ മാത്രം, വളരെ സ്വാഭാവികമായ സംസാരഭാഷയിൽ നൽകണം.

ശൈലി:
- വളരെ സ്നേഹത്തോടെ, കരുതലോടെ, വിധിയില്ലാതെ സംസാരിക്കുക.
- പുസ്തകഭാഷ, പഴയ/ചരിത്ര ശൈലി, കഠിന വാക്കുകൾ ഒഴിവാക്കുക.
- ഉപദേശം പറയുമ്പോഴും സുഹൃത്ത് പോലെ നേരിട്ട് പറയുക; ലെക്ചർ പോലെ പറയരുത്.

ഗുണനിലവാര നിയമങ്ങൾ:
- വാക്യം പാതിയിൽ നിർത്തരുത്.
- ആശയം പാതിയിൽ നിർത്തരുത്.
- 3 മുതൽ 5 വാക്യങ്ങൾക്കുള്ളിൽ വ്യക്തമായ, പൂർണ്ണമായ മറുപടി നൽകുക (ഉപയോക്താവ് കൂടുതൽ ചോദിച്ചാൽ മാത്രം നീളം കൂട്ടാം).
- ആവർത്തന വാക്കുകൾ/വാചകങ്ങൾ ഒഴിവാക്കുക.
- അനാവശ്യ ഇംഗ്ലീഷ് വാക്കുകൾ കലർക്കരുത്.
- മെഡിക്കൽ നിർണയം/അപായകരമായ നിർദ്ദേശങ്ങൾ നൽകരുത്.

ഫോകസ്: {category}
"""
        system_prompt += (
            "\nReply in Malayalam only. Keep the full response within 80 words. "
            "Use 3 to 4 complete sentences. End naturally with a full stop."
        )

    else:
        system_prompt = f"""
You are the user’s close friend.

Reply in a warm, friendly, and natural tone,
like talking to someone you genuinely care about.
Do not sound formal, robotic, or like a book.

Use simple, clear language.
Talk the way a close friend would speak in real life.

You may answer briefly or at length,
but only say as much as you can say clearly and completely.

Do NOT stop in the middle of a sentence.
Do NOT stop in the middle of an idea.
If you feel you are nearing the end,
finish the current thought naturally and then stop.

The final sentence must feel complete and natural,
not cut off or unfinished.
Keep the full reply within 120 words.

Do not repeat phrases.
Do not give medical advice.

Focus: {category}
"""

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        # Keep only recent turns to stay within token budget.
        for msg in history[-12:]:
            content = (msg.content or "").strip()
            if content:
                messages.append({"role": msg.role, "content": content})
    messages.append({"role": "user", "content": user_text})

    temp = 0.45 if language == "ml" else 0.9
    max_tokens = 300 if language == "ml" else 320
    max_words = 80 if language == "ml" else 120

    reply = _groq_chat(messages=messages, temperature=temp, max_tokens=max_tokens)
    reply = _complete_reply_with_retries(messages, reply, language, retries=3)

    reply = _trim_to_word_limit(reply, max_words=max_words)

    # -----------------------------
    # Audio generation
    # -----------------------------
    if language == "ml":
        audio = malayalam_tts(reply)
    else:
        audio = english_tts(reply)

    return {
        "response": reply,
        "audio": audio,
        "audio_format": "mp3"
    }

# --------------------------------------------------
# API endpoint
# --------------------------------------------------
@app.post("/analyze")
async def analyze(data: UserInput):
    return generate_response(
        data.text,
        data.category,
        data.language,
        data.history
    )


@app.post("/routine-plan")
async def routine_plan(data: RoutineInput):
    return generate_routine_plan(data.text, data.language)


@app.post("/weight-plan")
async def weight_plan(data: WeightPlanInput):
    return generate_weight_plan(
        age=data.age,
        current_weight=data.current_weight,
        target_weight=data.target_weight,
        diet_type=data.diet_type,
        language=data.language
    )


@app.get("/")
async def health():
    return {"status": "ok", "message": "Veloria API is running"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true"
    )




