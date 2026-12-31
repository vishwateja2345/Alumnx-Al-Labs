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
ACCESS_SECRET=os.getenv("EVALUATOR_ACCESS_SECRET","")
HOSTED=bool(os.getenv("RENDER") or os.getenv("REQUIRE_EVALUATOR_AUTH")=="1" or not agent.DEMO_KB)
AUTH_REQUIRED=bool(HOSTED or ACCESS_SECRET)
SECRET=os.getenv("SESSION_SECRET") or secrets.token_urlsafe(32)
if AUTH_REQUIRED and (len(ACCESS_SECRET)<24 or len(os.getenv("SESSION_SECRET",""))<32):
    raise RuntimeError("Configure independent random evaluator access and session secrets (minimum 24 and 32 characters)")
if AUTH_REQUIRED and ACCESS_SECRET==SECRET:raise RuntimeError("Evaluator and session secrets must be independent")
if store.PG and not os.getenv("SESSION_SECRET"):raise RuntimeError("Set SESSION_SECRET for persistent hosted sessions")
SECURE_COOKIE=bool(os.getenv("RENDER") or os.getenv("COOKIE_SECURE")=="1")
TURN_RESERVE_USD=0.015
BUDGET_CAP_USD=float(os.getenv("CAREERCOMPASS_BUDGET_USD","0.30"))
if not (0.015<=BUDGET_CAP_USD<=5):raise RuntimeError("CAREERCOMPASS_BUDGET_USD must be between 0.015 and 5")
COOKIE_TTL=7*24*60*60
APP_ROOT=Path(__file__).resolve().parents[1]
PUBLIC=APP_ROOT/"frontend"/"dist"
def sign(value):
    # Rotating either environment-only secret invalidates earlier grants.
    binding=hashlib.sha256(ACCESS_SECRET.encode()).hexdigest()
    return hmac.new(SECRET.encode(),(value+"."+binding).encode(),hashlib.sha256).hexdigest()
def owner(req:Request):
    v=req.cookies.get("cc_session","").split(".")
    if len(v)==3 and len(v[0])<=64 and v[1].isdigit() and len(v[1])<=12:
        if int(v[1])>=int(time.time()) and hmac.compare_digest(sign(v[0]+"."+v[1]),v[2]):return v[0]
    raise HTTPException(401,"Evaluator access required" if AUTH_REQUIRED else "Start a session first")
def new_session(res:Response):
    u=secrets.token_urlsafe(24);value=u+"."+str(int(time.time())+COOKIE_TTL)
    res.set_cookie("cc_session",value+"."+sign(value),httponly=True,samesite="strict",secure=SECURE_COOKIE,max_age=COOKIE_TTL)
    return u
@asynccontextmanager
async def lifespan(app):
    store.init(agent.KB,agent.VECTORS);yield
app=FastAPI(title="CareerCompass",lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
# In-memory request throttles are supplemental; hosted credit reservation persists in DB.
rate_state={}
RATE_LOCK=__import__("threading").Lock()
def throttle(key,count,window=60):
    current=time.monotonic()
    with RATE_LOCK:
        if len(rate_state)>20000:
            expired=[k for k,q in rate_state.items() if not q or q[-1]<current-900]
            for k in expired:rate_state.pop(k,None)
            if len(rate_state)>20000:raise HTTPException(429,"Server request limit reached")
        q=rate_state.setdefault(key,collections.deque())
        while q and q[0]<current-window:q.popleft()
        if len(q)>=count:raise HTTPException(429,"Request limit reached; try again later")
        q.append(current)
@app.middleware("http")
async def secure_api(req:Request,call_next):
    path=req.url.path
    if path.startswith("/api/"):
        if req.method not in {"GET","HEAD","OPTIONS"}:
            origin=req.headers.get("origin")
            if origin:
                from urllib.parse import urlsplit
                try:
                    parsed=urlsplit(origin)
                    if parsed.netloc.lower()!=req.headers.get("host","").lower() or parsed.scheme not in {"http","https"} or (SECURE_COOKIE and parsed.scheme!="https"):
                        return JSONResponse({"detail":"Origin not allowed"},status_code=403)
                except ValueError:return JSONResponse({"detail":"Origin not allowed"},status_code=403)
            length=req.headers.get("content-length")
            if length and (not length.isdigit() or int(length)>11*1024*1024):
                return JSONResponse({"detail":"Request too large"},status_code=413)
        if AUTH_REQUIRED and path not in {"/api/login","/api/session"}:
            try:u=owner(req);throttle(("api",u),80)
            except HTTPException as e:return JSONResponse({"detail":e.detail},status_code=e.status_code,headers={"Cache-Control":"no-store"})
    response=await call_next(req)
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    if path.startswith("/api/"):response.headers["Cache-Control"]="no-store"
    return response
class AccessRequest(BaseModel):
    # Prevent validation details from echoing passwords back to a client.
    secret:str=Field(default="",repr=False)
@app.post("/api/login")
async def login(req:Request,res:Response):
    throttle(("login-global",),40)
    throttle(("login-client", req.client.host if req.client else "unknown"),8)
    try:
        # Password only in bounded JSON POST body, never a query string or redirect URL.
        if len(await req.body())>4096:raise ValueError()
        supplied=(await req.json()).get("secret","")
        if not isinstance(supplied,str) or len(supplied)>512:raise ValueError()
    except Exception:raise HTTPException(400,"Invalid access request")
    if AUTH_REQUIRED and not hmac.compare_digest(supplied.encode(),ACCESS_SECRET.encode()):
        raise HTTPException(401,"Invalid evaluator access")
    new_session(res)
    return {"ok":True}
@app.post("/api/logout")
def logout(res:Response):
    res.delete_cookie("cc_session",httponly=True,samesite="strict",secure=SECURE_COOKIE)
    return {"ok":True}
@app.get("/healthz")
def healthcheck():return {"ok":True}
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
        if AUTH_REQUIRED:raise HTTPException(401,"Evaluator access required")
        new_session(res)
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
def limit(u):
    throttle(("chat",u),5)
    throttle(("chat-global",),20)
@app.post("/api/conversations/{cid}/chat")
async def chat(req:Request,cid:str,body:Chat):
    u=owner(req); past=store.history(u,cid); c=store.get(u,cid)
    if c is None:raise HTTPException(404)
    limit(u)
    if len(past)>=80:raise HTTPException(429,"Start a new conversation to respect development budget")
    if not agent.DEMO_KB and not store.reserve_budget(TURN_RESERVE_USD,BUDGET_CAP_USD):
        raise HTTPException(429,"The evaluation credit reservation limit has been reached")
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
    throttle(("resume",u),6)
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
def health(req:Request):
    if AUTH_REQUIRED:owner(req)
    return {"ok":True,"database":"postgresql" if store.PG else "sqlite-dev","kb_mode":"synthetic-demo" if agent.DEMO_KB else "private-official","knowledge_chunks":len(agent.KB["chunks"]),"embedding_model":agent.EMBEDDING,"embedded_chunks":len(agent.VECTORS),"mcp_configured":bool(os.getenv("ALUMNX_MCP_URL"))}
if PUBLIC.exists():
    app.mount("/assets",StaticFiles(directory=PUBLIC/"assets"),name="assets")
    @app.get("/",include_in_schema=False)
    def index():return FileResponse(PUBLIC/"index.html")
else:
    @app.get("/")
    def index():return {"message":"Build frontend with npm run build; API is running"}
