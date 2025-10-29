from fastapi import FastAPI,HTTPException,Request,UploadFile,File
from fastapi.responses import Response
from pydantic import BaseModel
from agent import Agent
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
limiter=Limiter(key_func=get_remote_address,default_limits=["60/minute"])

app=FastAPI()
app.add_middleware(
	CORSMiddleware,
	allow_origins=[ "http://localhost:5173"],
	allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)
app.state.limiter=limiter
app.add_middleware(SlowAPIMiddleware)
agent=Agent()

class Query(BaseModel):
    query:str

@app.post("/ask")
@limiter.limit("20/minute")
async def ask(request:Request,req:Query):
    try:
        reason,response=await agent.query_processing(req.query)
        return {"reason":reason,"response":response}
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))

@app.post("/ask-speech")
@limiter.limit("10/minute")
async def ask_speech(request:Request,audio:UploadFile=File(...)):
    try:
        audio_bytes=await audio.read()
        # Get content type from uploaded file, default to webm if not specified
        content_type = audio.content_type or "audio/webm"
        text=await agent.speech_to_text(audio_bytes,content_type=content_type)
        reason,response=await agent.query_processing(text)
        return {"transcription":text,"reason":reason,"response":response}
    except Exception as e:
        import logging
        logging.error(f"Ask speech error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
@limiter.limit("15/minute")
async def transcribe(request:Request,audio:UploadFile=File(...)):
    try:
        audio_bytes=await audio.read()
        # Get content type from uploaded file, default to webm if not specified
        content_type = audio.content_type or "audio/webm"
        text=await agent.speech_to_text(audio_bytes,content_type=content_type)
        return {"text":text}
    except Exception as e:
        import logging
        logging.error(f"Transcription error: {str(e)}")
        raise HTTPException(status_code=500,detail=str(e))

@app.post("/speak")
@limiter.limit("15/minute")
async def speak(request:Request,req:Query):
    try:
        audio_bytes=await agent.text_to_speech(req.query)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition":"attachment;filename=response.mp3"}
        )
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))       