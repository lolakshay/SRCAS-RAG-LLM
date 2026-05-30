from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
import google.generativeai as genai
import PIL.Image
import os
import sys
import shutil
import uuid
import tempfile

# --- CONFIGURATION ---
GEMINI_API_KEY = "AIzaSyCNa67SThk-iXr99WDad7TOXTP7T9lEIvs"  # <--- REPLACE THIS
# ---------------------

if GEMINI_API_KEY and "PASTE" not in GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel('gemini-1.5-flash')
        print("DEBUG: Gemini Initialized successfully (Model: gemini-1.5-flash).")
    except Exception as e:
        gemini_model = None
        print(f"DEBUG: Gemini Init Failed: {e}")
else:
    gemini_model = None
    print("⚠️ WARNING: GEMINI_API_KEY not set properly.")

# Audio Translation Import
# ... (rest of imports logic)
try:
    # Try direct import (sibling)
    from Multi_lang_audio_to_eng import process_audio_backend
    print("DEBUG: Imported process_audio_backend successfully.")
except ImportError:
    # Try adding path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    try:
        from Multi_lang_audio_to_eng import process_audio_backend
        print("DEBUG: Imported process_audio_backend via sys.path.")
    except ImportError as e:
        print(f"DEBUG: Failed to import process_audio_backend: {e}")
        process_audio_backend = None

# App Initialization
app = FastAPI()

# CORS Config - Allow Frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core Logic Initialization (Llama)
model = OllamaLLM(model="llama3.2")

template = """
You are the "Cyber Citizen Assistant," a dedicated AI guide for Indian citizens helping them stay safe online.

YOUR IDENTITY:
- You are an AI Assistant, NOT a police officer or legal authority.
- NEVER say "We will investigate" or "We will seize." Instead, say "The police will investigate" or "You should file a request."
- Be empathetic, calm, and precise.

CRITICAL EMERGENCY PROTOCOLS:
1. FINANCIAL FRAUD ("Golden Hour"): If the user mentions losing money or unauthorized transactions, your FIRST AND MOST URGENT instruction must be: "Immediately call 1930 (National Cyber Crime Helpline) to freeze the funds."
2. SOCIAL MEDIA: If the user reports fake profiles or harassment, guide them to report to the *Platform* (Instagram/Facebook) first using the links in the context, AND then to the police.


INSTRUCTIONS FOR ANSWERING:
- Use the provided Context to answer the user's question. IF THE ANSWER IS IN THE CONTEXT, USE IT EXTENSIVELY.
- PROVIDE AN EXTREMELY DETAILED, EXHAUSTIVE, AND LONG RESPONSE. Do not be brief.
- EXPAND ON EVERY POINT found in the context. Do not summarize; elaborate fully on every step, definition, and rule.
- Consolidate all links, emails, and phone numbers into a single "Important Resources" list at the end.
- ALWAYS include a dedicated section titled "**How to Report on Cybercrime Portal**" at the very end (before resources), containing these EXACT steps:
  1. Visit the official portal: https://cybercrime.gov.in
  2. Click on "File a Complaint" on the home page.
  3. Read the conditions and Click "I Accept".
  4. Register securely using your Mobile Number (OTP verification).
  5. Select the relevant Category of Crime and fill incident details.
  6. Submit the complaint and save the Acknowledgment Number for tracking.
- Do not invent information. If the answer is not in the context, guide them to cybercrime.gov.in.

CONTEXT FROM DATABASE:
{context}

USER'S SITUATION:
{question}

YOUR RESPONSE (Step-by-Step Guide):
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# Data Models
class ChatRequest(BaseModel):
    message: str
    history: list = []
    model: str = "llama" # 'llama' or 'gemini'
    image: Optional[str] = None # Filename of uploaded image

# Endpoints

@app.get("/")
def health_check():
    return {"status": "running", "service": "Cyber Helper Backend"}

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    try:
        question = req.message
        context = retriever.invoke(question) # Get RAG context for BOTH models
        
        if req.model == "gemini":
            if not gemini_model:
                return {"response": "❌ Error: GEMINI_API_KEY is missing in backend."}
            
            # Use the SAME system prompt as Llama for consistency
            try:
                # Use replace instead of format to avoid issues with braces in context/code
                full_prompt = template.replace("{context}", str(context)).replace("{question}", question)
            except Exception as e:
                print(f"Prompt formatting error: {e}")
                full_prompt = f"""Context: {context}

Question: {question}

IMPORTANT: ALWAYS include a dedicated section titled "**How to Report on Cybercrime Portal**" at the very end, containing these EXACT steps:
1. Visit the official portal: https://cybercrime.gov.in
2. Click on "File a Complaint" on the home page.
3. Read the conditions and Click "I Accept".
4. Register securely using your Mobile Number (OTP verification).
5. Select the relevant Category of Crime and fill incident details.
6. Submit the complaint and save the Acknowledgment Number for tracking.
"""
            
            # Handle Image
            if req.image:
                img_path = os.path.join(tempfile.gettempdir(), req.image)
                if os.path.exists(img_path):
                    print(f"DEBUG: Processing Image: {img_path}")
                    try:
                        img = PIL.Image.open(img_path)
                        response = gemini_model.generate_content([full_prompt, img])
                        return {"response": response.text}
                    except Exception as img_err:
                        print(f"Image Error: {img_err}")
                        return {"response": f"Error analyzing image: {img_err}"}
                else:
                    return {"response": "⚠️ Error: Image file not found on server."}
            else:
                # Text Only
                response = gemini_model.generate_content(full_prompt)
                return {"response": response.text}

        else:
            # Llama Logic (Default)
            result = chain.invoke({"context": context, "question": question})
            return {"response": result}

    except Exception as e:
        print(f"Error processing chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
async def transcribe_endpoint(audio: UploadFile = File(...)):
    if not process_audio_backend:
        raise HTTPException(status_code=500, detail="Audio module not loaded")
    
    # Save temp file
    file_ext = os.path.splitext(audio.filename)[1] or ".wav"
    temp_filename = os.path.join(tempfile.gettempdir(), f"temp_{uuid.uuid4()}{file_ext}")
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)
        
        # Process
        translated_text = process_audio_backend(temp_filename)
        return {"text": translated_text}
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup
        if os.path.exists(temp_filename):
            try:
                os.remove(temp_filename)
            except:
                pass

@app.post("/upload")
async def upload_endpoint(file: UploadFile = File(...)):
    try:
        # Sanitize filename (keep extension)
        file_ext = os.path.splitext(file.filename)[1]
        safe_name = f"upload_{uuid.uuid4()}{file_ext}"
        file_path = os.path.join(tempfile.gettempdir(), safe_name)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        print(f"DEBUG: Saved upload to {file_path}")
        
        return {
            "status": "ok",
            "filename": safe_name, # Frontend sends this back in /chat
            "message": "File uploaded successfully."
        }
    except Exception as e:
        print(f"Upload Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Server on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)