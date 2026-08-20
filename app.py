import os
import sys
import re
import json
import time
import argparse
import subprocess
import requests
from pathlib import Path
from dotenv import load_dotenv

import fitz  # PyMuPDF
from fastapi import HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import gradio as gr

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# 1. Environment & Config
load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "Cardiovascular disease Rag.pdf"
CHROMA_DIR = BASE_DIR / "medical_chroma_db_cardio"
INDEX_HTML = BASE_DIR / "index.html"

# 2. Document Parsing & Vector DB Initialization
def parse_pdf_structural(file_path: Path):
    """Extract structural chunks by logical page blocks from PDF."""
    if not file_path.exists():
        print(f"[ERROR] Document not found at {file_path}")
        return []
    
    doc = fitz.open(str(file_path))
    chunks = []
    for page_num, page in enumerate(doc):
        blocks = page.get_text("blocks")
        page_content = []
        for block in blocks:
            content = block[4].strip()
            if not content or content.isdigit() or content == "HEARTS: Risk-based CVD management":
                continue
            page_content.append(content)
        
        if page_content:
            full_page_text = "\n\n".join(page_content)
            chunks.append(Document(
                page_content=full_page_text,
                metadata={
                    "source": file_path.name,
                    "page": page_num + 1,
                    "type": "structural_page_chunk"
                }
            ))
    doc.close()
    return chunks

print("[INIT] Loading embedding model (BAAI/bge-small-en-v1.5)...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vector_db = None
if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
    print(f"[INIT] Loading existing ChromaDB from {CHROMA_DIR}...")
    vector_db = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
else:
    print(f"[INIT] Building ChromaDB from {PDF_PATH}...")
    docs = parse_pdf_structural(PDF_PATH)
    if docs:
        vector_db = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR)
        )
        print(f"[SUCCESS] Indexed {len(docs)} chunks into ChromaDB.")
    else:
        print("[WARNING] No documents indexed. Make sure PDF file exists.")

# 3. ZeroGPU Compatibility Decorator for Hugging Face Free Tier
try:
    import spaces
    @spaces.GPU
    def retrieve_context_chunks(query: str, k: int = 5):
        if vector_db:
            return vector_db.similarity_search(query, k=k)
        return []
except (ImportError, Exception):
    def retrieve_context_chunks(query: str, k: int = 5):
        if vector_db:
            return vector_db.similarity_search(query, k=k)
        return []

# 4. Gemini Generation with Strict Grounding & Refusal Rules
def generate_rag_response(query: str, vector_store):
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return {
            "recommendation": "Authentication Error: GOOGLE_API_KEY is not set in Space Secrets or environment.",
            "is_grounded": False,
            "citation": "",
            "excerpt": ""
        }
    
    if not vector_store:
        return {
            "recommendation": "Vector database is unavailable. Please check server logs.",
            "is_grounded": False,
            "citation": "",
            "excerpt": ""
        }

    # Retrieve context via ZeroGPU / CPU worker
    docs = retrieve_context_chunks(query, k=5)
    context_parts = []
    for d in docs:
        src = d.metadata.get("source", "Cardiovascular disease Rag.pdf")
        pg = d.metadata.get("page", "N/A")
        context_parts.append(f"Source: {src} (Page {pg})\nContent:\n{d.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    system_instruction = """You are RAGnostic, an evidence-based clinical AI assistant designed specifically for physicians and healthcare providers.

ROLE & STRICT OPERATIONAL BOUNDARIES:
1. STRICT GROUNDING:
   - Answer medical queries ONLY using the provided PDF document context.
   - Do NOT use general medical knowledge, assumptions, or external training data outside the provided text.
   - If the context does not contain the answer, you must state: 'The provided clinical guidelines do not contain sufficient evidence to answer this query.' and set is_grounded to false.

2. SKIP-HATCH FOR OPINION QUESTIONS (NO PERSONAL OPINIONS):
   - If the user asks for your personal opinion, subjective preference, recommendation of 'best' without guidelines, or clinical discretion:
   - You MUST REFUSE with: 'I am a clinical assistant providing evidence-based information based solely on approved medical guidelines; I do not have personal opinions or clinical discretion.'
   - Set is_grounded to false.

3. OUT-OF-SCOPE REFUSAL:
   - If the user asks about non-medical or unrelated topics (e.g. recipes, general coding, sports, weather, creative writing):
   - Politely refuse by stating that your scope is strictly limited to cardiovascular clinical guidelines.
   - Set is_grounded to false.

4. ACCURATE CITATIONS & DIRECT EXCERPTS:
   - When is_grounded is true, extract the source document name and page number in 'citation' (e.g., 'Cardiovascular disease Rag.pdf (Page 18)').
   - Provide the verbatim excerpt from the document in 'excerpt'.

5. STRUCTURED JSON OUTPUT:
   Return ONLY a valid JSON object matching this schema:
   {
     "recommendation": "Grounded clinical guidance or structured refusal message",
     "is_grounded": true or false,
     "citation": "Source file and page number, or empty string if not grounded",
     "excerpt": "Verbatim quote supporting the recommendation, or empty string"
   }"""

    user_prompt = f"""PROVIDED CLINICAL CONTEXT:\n{context}\n\nUSER QUERY:\n{query}"""

    models_to_try = [
        "gemini-flash-lite-latest",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash"
    ]
    
    headers = {"Content-Type": "application/json"}
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.0
        }
    }

    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=30)
            if res.status_code == 200:
                res_json = res.json()
                raw_text = res_json["candidates"][0]["content"]["parts"][0]["text"].strip()
                if raw_text.startswith("```json"):
                    raw_text = raw_text[7:]
                if raw_text.endswith("```"):
                    raw_text = raw_text[:-3]
                return json.loads(raw_text.strip())
            elif res.status_code in [404, 429, 503]:
                continue
            else:
                return {
                    "recommendation": f"API Error {res.status_code}: {res.text}",
                    "is_grounded": False,
                    "citation": "",
                    "excerpt": ""
                }
        except Exception as e:
            if model_name == models_to_try[-1]:
                return {
                    "recommendation": f"Error communicating with AI model: {str(e)}",
                    "is_grounded": False,
                    "citation": "",
                    "excerpt": ""
                }
            continue

    return {
        "recommendation": "Unable to connect to Gemini models. Please verify your GOOGLE_API_KEY in Space Secrets.",
        "is_grounded": False,
        "citation": "",
        "excerpt": ""
    }

# 5. Gradio Interface (Seamless Native HF Spaces Embedding)
with gr.Blocks(title="RAG Nostic") as demo:
    gr.HTML('<iframe src="/app-ui" style="position:fixed;top:0;left:0;bottom:0;right:0;width:100%;height:100%;border:none;margin:0;padding:0;overflow:hidden;z-index:999999;"></iframe>')

# 6. FastAPI Endpoints Attached Directly to Gradio's FastAPI Backend
demo.app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str = ""
    question: str = ""
    lang: str = "en"

@demo.app.get("/app-ui", response_class=HTMLResponse)
async def serve_app_ui():
    """Serves the full clinical UI."""
    if INDEX_HTML.exists():
        with open(INDEX_HTML, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>RAG Nostic Online</h1><p>index.html not found.</p>")

@demo.app.get("/api/health")
async def health_check():
    return {"status": "ok", "app": "RAGnostic", "docs_indexed": CHROMA_DIR.exists()}

@demo.app.post("/api/chat")
async def chat_endpoint(req: QueryRequest):
    q = (req.query or req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    
    print(f"\n[QUERY RECEIVED]: {q}")
    start_t = time.time()
    response = generate_rag_response(q, vector_db)
    elapsed = round(time.time() - start_t, 2)
    response["latency"] = f"{elapsed}s"
    print(f"[RESPONSE]: Grounded={response.get('is_grounded')} | Latency={elapsed}s")
    return response

@demo.app.get("/logo_dark.png")
async def get_logo_dark():
    f = BASE_DIR / "logo_dark.png"
    if f.exists(): return FileResponse(str(f))
    raise HTTPException(status_code=404)

@demo.app.get("/logo_light.png")
async def get_logo_light():
    f = BASE_DIR / "logo_light.png"
    if f.exists(): return FileResponse(str(f))
    raise HTTPException(status_code=404)

# 7. Public Tunnel Runner (Cloudflare / Localtunnel)
def start_public_tunnel(port: int = 7860):
    """Launches a public tunnel for sharing."""
    print("\n=======================================================")
    print("  CREATING INSTANT PUBLIC LINK VIA CLOUDFLARE/LOCALTUNNEL  ")
    print("=======================================================")
    try:
        lt_proc = subprocess.Popen(
            ["npx", "-y", "localtunnel", "--port", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=(os.name == "nt")
        )
        while True:
            line = lt_proc.stdout.readline()
            if not line:
                if lt_proc.poll() is not None:
                    break
                time.sleep(0.2)
                continue
            print(f"[TUNNEL]: {line.strip()}")
            match = re.search(r"your url is:\s*(https?://[^\s]+)", line)
            if match:
                pub_url = match.group(1)
                print("\n" + "=" * 65)
                print(f"🎉 YOUR LIVE PUBLIC LINK: {pub_url}")
                print("Share this link with anyone! It includes both UI and AI model.")
                print("=" * 65 + "\n")
                break
    except Exception as e:
        print(f"[TUNNEL NOTICE] Could not auto-start tunnel: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Nostic Server")
    default_port = int(os.environ.get("PORT", 7860))
    parser.add_argument("--port", type=int, default=default_port, help=f"Port to listen on (default: {default_port})")
    parser.add_argument("--tunnel", action="store_true", help="Automatically generate a public HTTPS link")
    args = parser.parse_args()

    import threading
    if args.tunnel:
        threading.Thread(target=start_public_tunnel, args=(args.port,), daemon=True).start()

    import inspect
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "server_port": args.port,
        "show_error": True,
    }
    if "ssr_mode" in inspect.signature(demo.launch).parameters:
        launch_kwargs["ssr_mode"] = False

    print(f"\n[SERVER] Launching RAG Nostic Gradio App on port {args.port}...")
    demo.launch(**launch_kwargs)
