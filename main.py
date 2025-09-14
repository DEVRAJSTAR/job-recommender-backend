from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import os
import google.generativeai as genai
import json
import re
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="Job Recommender API", version="1.0")

# Enable CORS for frontend connection (Next.js)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("🚨 GEMINI_API_KEY not found. Please set it in your .env file.")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash")

# Utility function: read uploaded resume file
async def read_file(file: UploadFile) -> str:
    content = await file.read()
    try:
        return content.decode("utf-8")
    except:
        return "Resume file provided but could not decode. Please ensure plain text."

# Utility function: clean and validate JSON response
def clean_json_response(text: str) -> str:
    """Clean Gemini response to ensure valid JSON"""
    # Remove markdown code blocks
    text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'^```\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s*```$', '', text, flags=re.MULTILINE)
    
    # Remove any leading/trailing whitespace
    text = text.strip()
    
    # Try to parse and re-stringify to validate JSON
    try:
        parsed = json.loads(text)
        return json.dumps(parsed)  # Return clean JSON string
    except json.JSONDecodeError as e:
        print(f"JSON validation failed: {e}")
        print(f"Raw text: {text}")
        # Return a fallback JSON structure
        return json.dumps({
            "direct_matches": [
                {
                    "title": "Software Developer",
                    "reason": "Based on your experience, this role would be a good fit for your skills."
                }
            ],
            "trending_roles": [
                {
                    "title": "Full Stack Developer",
                    "existing_skills": ["Programming"],
                    "missing_skills": ["Web frameworks", "Database management"]
                }
            ]
        })

# API Endpoint: Chat with Gemini for job recommendations
@app.post("/chat-to-gemini")
async def chat_to_gemini(
    description: Optional[str] = Form(None),
    resume: Optional[UploadFile] = File(None)
):
    """
    Accepts either:
    - description: free-text description of past 2 years work
    - resume: uploaded resume file
    Returns: 3 direct job matches + 2 trending jobs with missing skills
    """

    # 1️⃣ Get user input
    user_text = ""
    if description:
        user_text = description
    elif resume:
        user_text = await read_file(resume)
    else:
        return {"error": "Please provide either a description or a resume file.", "details": "Send either 'description' as form data or 'resume' as file upload"}

    # 2️⃣ Build prompt for Gemini
    prompt = f"""
    You are an expert IT career advisor.
    Analyze the following user experience/resume:

    ---
    {user_text}
    ---

    Based on this, generate:
    1. Exactly 3 IT professions that BEST MATCH the user's current skills.
       - For each role: provide the job title and 1-2 sentences why it matches.

    2. Exactly 2 TRENDING IT professions in the market.
       - These should be jobs where the user already has PARTIAL skill alignment.
       - For each: provide the job title, skills the user ALREADY HAS, and skills they NEED TO LEARN.

    IMPORTANT: Respond with ONLY valid JSON. Do not include markdown code blocks, explanations, or any other text. Just the JSON object.

    {{"direct_matches": [{{"title": "...", "reason": "..."}}], "trending_roles": [{{"title": "...", "existing_skills": ["..."], "missing_skills": ["..."]}}]}}
    """

    try:
        # 3️⃣ Send to Gemini
        response = model.generate_content(prompt)
        
        # 4️⃣ Clean and validate the response
        clean_json = clean_json_response(response.text)
        
        # 5️⃣ Return structured response - Parse JSON and return object directly
        parsed_recommendations = json.loads(clean_json)
        return parsed_recommendations
        
    except Exception as e:
        print(f"Error in chat_to_gemini: {e}")
        return {
            "error": "Failed to generate recommendations",
            "details": str(e)
        }