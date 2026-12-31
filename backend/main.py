from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1]/".env")
import os, json, secrets,hmac,hashlib,io,zipfile,time,asyncio,collections
from contextlib import asynccontextmanager
from fastapi import FastAPI,Request,Response,HTTPException,UploadFile,File
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from . import agent,store
SECRET=os.getenv("SESSION_SECRET") or secrets.token_urlsafe(32)
if store.PG and not os.getenv("SESSION_SECRET"):raise RuntimeError("Set SESSION_SECRET for persistent hosted sessions")
APP_ROOT=Path(__file__).resolve().parents[1]
PUBLIC=APP_ROOT/"frontend"/"dist"
def sign(value):return hmac.new(SECRET.encode(),value.encode(),hashlib.sha256).hexdigest()
def owner(req:Request):
    v=req.cookies.get("cc_session","").split(".")
    if len(v)==2 and hmac.compare_digest(sign(v[0]),v[1]):return v[0]
    raise HTTPException(401,"Start a session first")
@asynccontextmanager
async def lifespan(app):
    store.init(agent.KB,agent.VECTORS);yield
app=FastAPI(title="CareerCompass",lifespan=lifespan)
class Chat(BaseModel):
    query:str=Field(min_length=1,max_length=1500)
    use_resume_for_jobs:bool=False
class Profile(BaseModel):
    skills:list[str]=Field(default_factory=list,max_length=30)
    qualification:str=""
    experience:str=""
    role:str=""
    location:str=""
    months_full_time:int|None=Field(None,ge=0,le=600)
    months_internship:int|None=Field(None,ge=0,le=120)
class Feedback(BaseModel):
    rating:str
@app.get("/api/session")
def session(req:Request,res:Response):
    try:u=owner(req)
    except HTTPException:
        u=secrets.token_urlsafe(24); res.set_cookie("cc_session",u+"."+sign(u),httponly=True,samesite="strict",secure=os.getenv("COOKIE_SECURE")=="1",max_age=60*60*24*30)
    return {"ok":True,"database":"PostgreSQL + pgvector" if store.PG else "SQLite development fallback","model":agent.MODEL,"kb_mode":"synthetic-demo" if agent.DEMO_KB else "private-official","kb_revision":str(agent.KB["revision"]),"chunks":len(agent.KB["chunks"]),"vectors":len(agent.VECTORS),"mcp_configured":bool(os.getenv("ALUMNX_MCP_URL"))}
@app.get("/api/conversations")
def list_convos(req:Request):return store.list_convos(owner(req))
@app.post("/api/conversations")
def new(req:Request):return {"id":store.create(owner(req))}
@app.get("/api/conversations/{cid}")
def history(req:Request,cid:str):
    u=owner(req);c=store.get(u,cid)
    if not c:raise HTTPException(404,"Conversation not found")
    return {"conversation":c,"messages":store.history(u,cid)}
@app.delete("/api/conversations/{cid}")
def erase(req:Request,cid:str):
    if not store.erase(owner(req),cid):raise HTTPException(404)
    return {"ok":True}
rate_state={}
def limit(u):
    now=time.time()
    q=rate_state.setdefault(u,collections.deque())
    while q and q[0]<now-60:q.popleft()
    if len(q)>=5:raise HTTPException(429,"Five chat turns per minute; try shortly")
    q.append(now)
@app.post("/api/conversations/{cid}/chat")
async def chat(req:Request,cid:str,body:Chat):
    u=owner(req); past=store.history(u,cid); c=store.get(u,cid)
    if c is None:raise HTTPException(404)
    limit(u)
    if len(past)>=80:raise HTTPException(429,"Start a new conversation to respect development budget")
    # Protect organiser credits and retain only redacted user queries.
    query=agent.redact(body.query)
    store.add(u,cid,"user",query)
    async def events():
        yield "event: stage\ndata: "+json.dumps({"stage":"Classifying request and retrieving relevant evidence"})+"\n\n"
        result=await asyncio.to_thread(agent.answer,query,past,c.get("profile"),body.use_resume_for_jobs)
        mid=store.add(u,cid,"assistant",result["answer"],result)
        yield "event: result\ndata: "+json.dumps({"id":mid,"role":"assistant","content":result["answer"],"metadata":result},ensure_ascii=False)+"\n\n"
    return StreamingResponse(events(),media_type="text/event-stream",headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})
@app.post("/api/conversations/{cid}/resume")
async def resume(req:Request,cid:str,file:UploadFile=File(...)):
    u=owner(req)
    if not store.get(u,cid):raise HTTPException(404)
    raw=await file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024:raise HTTPException(413,"Resume limit is 10 MB")
    def parse():
        if raw.startswith(b"%PDF"):
            from pypdf import PdfReader
            r=PdfReader(io.BytesIO(raw))
            if r.is_encrypted:raise ValueError("Encrypted PDF is not supported")
            if len(r.pages)>20:raise ValueError("Resume exceeds 20 pages")
            return "\n".join((p.extract_text() or "") for p in r.pages)
        if raw.startswith(b"PK"):
            from docx import Document
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                infos=z.infolist()
                if len(infos)>2000 or sum(x.file_size for x in infos)>25*1024*1024 or "word/document.xml" not in z.namelist():raise ValueError("Not a bounded DOCX resume")
            d=Document(io.BytesIO(raw));return "\n".join([p.text for p in d.paragraphs]+[c.text for t in d.tables for row in t.rows for c in row.cells])
        raise ValueError("Upload PDF or DOCX")
    try:text=await asyncio.wait_for(asyncio.to_thread(parse),timeout=12)
    except (ValueError,asyncio.TimeoutError) as e:raise HTTPException(422,str(e) or "Resume extraction timed out")
    except Exception:raise HTTPException(422,"The document could not be safely parsed")
    if not text.strip():raise HTTPException(422,"No selectable text was extracted; upload an accessible PDF or DOCX")
    profile=agent.profile_local(text[:30000])
    # Return reviewable safe profile; file contents are never saved or sent to model.
    return {"profile":profile,"privacy":"Raw document processed locally and discarded; review the extracted attributes before saving or external matching."}
@app.put("/api/conversations/{cid}/profile")
def save_profile(req:Request,cid:str,p:Profile):
    u=owner(req)
    if not store.get(u,cid):raise HTTPException(404)
    data=agent.safe_profile(p.model_dump())
    store.profile(u,cid,data)
    return {"profile":data}
@app.put("/api/messages/{mid}/feedback")
def feedback(req:Request,mid:str,p:Feedback):
    if p.rating not in {"happy","neutral","not_happy"}:raise HTTPException(422,"Invalid feedback")
    if not store.rate(owner(req),mid,p.rating):raise HTTPException(404)
    return {"ok":True}
@app.get("/api/analytics")
def analytics(req:Request):return store.analytics(owner(req))
@app.get("/api/health")
def health():return {"ok":True,"database":"postgresql" if store.PG else "sqlite-dev","kb_mode":"synthetic-demo" if agent.DEMO_KB else "private-official","knowledge_chunks":len(agent.KB["chunks"]),"embedding_model":agent.EMBEDDING,"embedded_chunks":len(agent.VECTORS),"mcp_configured":bool(os.getenv("ALUMNX_MCP_URL"))}
if PUBLIC.exists():
    app.mount("/assets",StaticFiles(directory=PUBLIC/"assets"),name="assets")
    @app.get("/",include_in_schema=False)
    def index():return FileResponse(PUBLIC/"index.html")
else:
    @app.get("/")
    def index():return {"message":"Build frontend with npm run build; API is running"}
