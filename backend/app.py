from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import shutil
from llm.chat import chat
from llm.vision import image_qa
from llm.pdf import ask_pdf
import os
from fastapi.responses import StreamingResponse

app = FastAPI()
UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Enable CORS for UI access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
def chat_api(message: str = Form(...)):
    return {"response": chat(message)}

@app.post("/image")
def image_api(
    file: UploadFile = File(...),
    question: str = Form(...)
):
    image_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(image_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Only call vision model, do NOT send to chat model
    vision_answer = image_qa(image_path, question)

    return {"response": vision_answer}

@app.post("/pdf")
def pdf_api(
    file: UploadFile = File(...),
    question: str = Form(...)
):
    path = os.path.join(UPLOAD_DIR, file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Use only PDF model output
    return {"response": ask_pdf(path, question)}

# Optional test route
@app.get("/test-cors")
def test_cors():
    return {"response": "CORS header is now present"}


@app.post("/chat-stream")
def chat_stream_api(message: str = Form(...)):
    def token_stream():
        proc = subprocess.Popen(
            BASE_CMD + ["-p", message],
            stdout=subprocess.PIPE,
            text=True
        )
        for line in proc.stdout:
            yield line  # send token chunks

    return StreamingResponse(token_stream(), media_type="text/event-stream")
