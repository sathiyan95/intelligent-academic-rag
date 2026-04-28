from fastapi import FastAPI, Request, File, UploadFile, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
import uvicorn
import os
import time
from rag_engine import process_documents, answer_question, clear_vector_store, get_stats, DATA_DIR

app = FastAPI(title="ScholarSearch")

# Create directories
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# In-memory stats (for demo analytics)
analytics = {
    "questions_asked": 0,
    "total_time": 0.0,
    "history": [],
    "recent_activity": []
}

def log_activity(action):
    analytics["recent_activity"].insert(0, {"time": time.strftime("%I:%M %p"), "action": action})
    if len(analytics["recent_activity"]) > 10:
        analytics["recent_activity"].pop()

@app.get("/", response_class=HTMLResponse)
async def landing_page(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    stats = get_stats()
    return templates.TemplateResponse("dashboard.html", {
        "request": request,
        "stats": stats,
        "analytics": analytics
    })

@app.get("/knowledge", response_class=HTMLResponse)
async def knowledge(request: Request):
    stats = get_stats()
    return templates.TemplateResponse("knowledge.html", {
        "request": request,
        "stats": stats
    })

@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    file_paths = []
    for file in files:
        if file.filename.endswith(".pdf"):
            path = os.path.join(DATA_DIR, file.filename)
            content = await file.read()
            with open(path, "wb") as f:
                f.write(content)
            file_paths.append(path)
            
    num_files, num_chunks, file_stats = process_documents(file_paths)
    if num_chunks > 0:
        log_activity(f"Uploaded and indexed {num_files} files ({num_chunks} chunks).")
        return {"success": True, "message": f"Successfully indexed {num_chunks} sections."}
    return {"success": False, "message": "Failed to extract text."}

@app.post("/api/clear")
async def clear_data():
    clear_vector_store()
    log_activity("Cleared the entire knowledge base.")
    return {"success": True}

@app.get("/ask", response_class=HTMLResponse)
async def ask_page(request: Request):
    return templates.TemplateResponse("ask.html", {"request": request})

@app.post("/api/ask")
async def ask_api(request: Request):
    data = await request.json()
    question = data.get("question", "")
    
    if not question.strip():
        return {"error": "Empty question"}
        
    res = answer_question(question)
    
    analytics["questions_asked"] += 1
    analytics["total_time"] += res["time_taken"]
    
    if res["found"]:
        log_activity(f"Searched: '{question[:30]}...' -> Match Found")
        analytics["history"].insert(0, {"q": question, "res": res})
    else:
        log_activity(f"Searched: '{question[:30]}...' -> No Match")
        
    return res

@app.get("/settings", response_class=HTMLResponse)
async def settings(request: Request):
    return templates.TemplateResponse("settings.html", {"request": request})

@app.get("/api/download/history")
async def download_history():
    history_text = "ScholarSearch Search History\n==========================\n\n"
    for item in analytics["history"]:
        history_text += f"Q: {item['q']}\nA: {item['res']['answer']}\nScore: {item['res']['sources'][0]['score']}%\n\n"
        
    with open("static/history.txt", "w") as f:
        f.write(history_text)
    return FileResponse("static/history.txt", filename="scholarsearch_history.txt")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
