"""Durable tenant-scoped conversation storage. PostgreSQL/pgvector is the production path.
SQLite is a development-only fallback; exact cosine and local lexical retrieval remain available."""
import os,json,sqlite3,uuid,datetime,threading
from pathlib import Path
from contextlib import contextmanager
DB_URL=os.getenv("DATABASE_URL","")
PG=bool(DB_URL)
LOCK=threading.RLock()
SQLITE_PATH=os.getenv("SQLITE_PATH","careercompass.sqlite3")
# Never use Supabase's exposed public schema for application data.
PRIVATE_SCHEMA="careercompass_private"
def secure_schema(c):
    c.execute("CREATE SCHEMA IF NOT EXISTS careercompass_private")
    c.execute("REVOKE ALL ON SCHEMA careercompass_private FROM PUBLIC")
    c.execute("""DO $$ BEGIN
      IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON SCHEMA careercompass_private FROM anon;
        REVOKE ALL ON ALL TABLES IN SCHEMA careercompass_private FROM anon;
        ALTER DEFAULT PRIVILEGES IN SCHEMA careercompass_private REVOKE ALL ON TABLES FROM anon;
      END IF;
      IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON SCHEMA careercompass_private FROM authenticated;
        REVOKE ALL ON ALL TABLES IN SCHEMA careercompass_private FROM authenticated;
        ALTER DEFAULT PRIVILEGES IN SCHEMA careercompass_private REVOKE ALL ON TABLES FROM authenticated;
      END IF;
      END $$""")
    c.execute("REVOKE ALL ON ALL TABLES IN SCHEMA careercompass_private FROM PUBLIC")
    c.execute("ALTER DEFAULT PRIVILEGES IN SCHEMA careercompass_private REVOKE ALL ON TABLES FROM PUBLIC")
    for table in ("conversations","messages","feedback","kb_chunks","budget_reservations"):
        # Static identifiers; no caller input is interpolated.
        c.execute(f"ALTER TABLE IF EXISTS careercompass_private.{table} ENABLE ROW LEVEL SECURITY")
def connect():
    if PG:
        import psycopg
        from psycopg.rows import dict_row
        c=psycopg.connect(DB_URL,row_factory=dict_row,prepare_threshold=None,connect_timeout=15)
        c.execute("SET search_path TO careercompass_private, extensions, public")
        return c
    c=sqlite3.connect(SQLITE_PATH,timeout=10)
    c.row_factory=sqlite3.Row
    return c
def q(sql): return sql.replace("?", "%s") if PG else sql
@contextmanager
def db():
    with LOCK:
        c=connect()
        try: yield c; c.commit()
        except Exception: c.rollback(); raise
        finally:c.close()
def execute(c,sql,args=()):
    return c.execute(q(sql),args)
def init(kb,vectors):
    with db() as c:
        if PG:
            # Connect as an authorised backend-only owner, NOT an anon/authenticated role.
            secure_schema(c)
            c.execute("CREATE SCHEMA IF NOT EXISTS extensions")
            c.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions")
        for statement in [
          "CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, owner TEXT NOT NULL, title TEXT NOT NULL, updated TEXT NOT NULL, profile TEXT)",
          "CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT, created TEXT NOT NULL, FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE)",
          "CREATE TABLE IF NOT EXISTS feedback (message_id TEXT PRIMARY KEY, rating TEXT NOT NULL, updated TEXT NOT NULL, FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE)",
          "CREATE TABLE IF NOT EXISTS budget_reservations (id TEXT PRIMARY KEY, reserved_usd DOUBLE PRECISION NOT NULL, created TEXT NOT NULL)",
          "CREATE INDEX IF NOT EXISTS convo_owner ON conversations(owner, updated)",
          "CREATE INDEX IF NOT EXISTS msg_convo ON messages(conversation_id,created)"
        ]: execute(c,statement)
    if PG:
        with db() as c:
            execute(c,"""CREATE TABLE IF NOT EXISTS kb_chunks (id TEXT NOT NULL,revision TEXT NOT NULL,section TEXT NOT NULL,locator TEXT NOT NULL,body TEXT NOT NULL,embedding vector(768),search tsvector GENERATED ALWAYS AS (to_tsvector('english', section || ' ' || body)) STORED,PRIMARY KEY(id,revision))""")
            execute(c,"CREATE INDEX IF NOT EXISTS kb_search_idx ON kb_chunks USING GIN(search)")
            for i,ch in enumerate(kb["chunks"]):
                v=vectors[i] if i<len(vectors) else None
                v="["+",".join(map(str,v))+"]" if v else None
                execute(c,"INSERT INTO kb_chunks(id,revision,section,locator,body,embedding) VALUES(?,?,?,?,?,?::vector) ON CONFLICT(id,revision) DO UPDATE SET body=EXCLUDED.body,section=EXCLUDED.section,embedding=EXCLUDED.embedding",(ch["id"],kb["revision"],ch["section"],ch["locator"],ch["text"],v))
            secure_schema(c)
def reserve_budget(amount,cap):
    """Lifetime conservative turn reservations persist independently of conversations."""
    with db() as c:
        if PG:
            execute(c,"SELECT pg_advisory_xact_lock(1442219579)")
        else:
            execute(c,"BEGIN IMMEDIATE")
        row=execute(c,"SELECT COALESCE(SUM(reserved_usd),0) AS reserved FROM budget_reservations").fetchone()
        if float(row["reserved"])+amount>cap+1e-9:return False
        execute(c,"INSERT INTO budget_reservations(id,reserved_usd,created) VALUES(?,?,?)",(str(uuid.uuid4()),amount,now()))
        return True
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def create(owner,title="New conversation"):
    ident=str(uuid.uuid4())
    with db() as c:execute(c,"INSERT INTO conversations(id,owner,title,updated) VALUES(?,?,?,?)",(ident,owner,title,now()))
    return ident
def get(owner,cid):
    with db() as c:
        row=execute(c,"SELECT * FROM conversations WHERE owner=? AND id=?",(owner,cid)).fetchone()
        if not row:return None
        data=dict(row);data["profile"]=json.loads(data["profile"]) if data["profile"] else None
        return data
def list_convos(owner):
    with db() as c:return [dict(x) for x in execute(c,"SELECT id,title,updated FROM conversations WHERE owner=? ORDER BY updated DESC LIMIT 60",(owner,)).fetchall()]
def history(owner,cid):
    if not get(owner,cid):return None
    with db() as c:
        out=[]
        for row in execute(c,"SELECT m.*,f.rating FROM messages m LEFT JOIN feedback f ON f.message_id=m.id WHERE conversation_id=? ORDER BY created,id",(cid,)).fetchall():
            x=dict(row);x["metadata"]=json.loads(x["metadata"]) if x["metadata"] else {};out.append(x)
        return out
def add(owner,cid,role,content,meta=None):
    convo=get(owner,cid)
    if not convo:raise KeyError("conversation not found")
    ident=str(uuid.uuid4());stamp=now()
    with db() as c:
        execute(c,"INSERT INTO messages(id,conversation_id,role,content,metadata,created) VALUES(?,?,?,?,?,?)",(ident,cid,role,content,json.dumps(meta or {}),stamp))
        title=content[:65] if role=="user" and convo["title"]=="New conversation" else convo["title"]
        execute(c,"UPDATE conversations SET updated=?,title=? WHERE id=? AND owner=?",(stamp,title,cid,owner))
    return ident
def profile(owner,cid,profile):
    if not get(owner,cid):raise KeyError
    with db() as c:execute(c,"UPDATE conversations SET profile=?,updated=? WHERE id=? AND owner=?",(json.dumps(profile),now(),cid,owner))
def rate(owner,mid,rating):
    with db() as c:
        found=execute(c,"SELECT m.id FROM messages m JOIN conversations c ON c.id=m.conversation_id WHERE m.id=? AND c.owner=? AND m.role='assistant'",(mid,owner)).fetchone()
        if not found:return False
        execute(c,"INSERT INTO feedback(message_id,rating,updated) VALUES(?,?,?) ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,updated=excluded.updated",(mid,rating,now()))
        return True
def erase(owner,cid):
    if not get(owner,cid):return False
    with db() as c:
        execute(c,"DELETE FROM feedback WHERE message_id IN (SELECT id FROM messages WHERE conversation_id=?)",(cid,))
        execute(c,"DELETE FROM messages WHERE conversation_id=?",(cid,))
        execute(c,"DELETE FROM conversations WHERE id=? AND owner=?",(cid,owner))
    return True
def analytics(owner):
    from collections import Counter
    cats=Counter();human=Counter();ai=Counter();stages={};conversations=[];total={"input":0,"output":0,"embedding":0,"cost_usd":0,"queries":0}
    for convo in list_convos(owner):
        agg={"id":convo["id"],"title":convo["title"],"queries":0,"input":0,"output":0,"embedding":0,"cost_usd":0}
        for m in history(owner,convo["id"]) or []:
            if m["role"]!="assistant":continue
            meta=m["metadata"];agg["queries"]+=1;cats[meta.get("category","other")]+=1
            if m.get("rating"):human[m["rating"]]+=1
            else:ai[meta.get("sentiment","unlabelled")]+=1
            for item in meta.get("ledger",[]):
                k=item.get("stage","other");stage=stages.setdefault(k,{"input":0,"output":0,"embedding":0,"cost_usd":0})
                for v in ["input","output","embedding","cost_usd"]:
                    amount=item.get(v,0);stage[v]+=amount;agg[v]+=amount
        for k in total:total[k]+=agg[k]
        conversations.append(agg)
    return {"total":total,"categories":dict(cats),"human_feedback":dict(human),"ai_evaluated_unrated":dict(ai),"stages":stages,"conversations":conversations}
def pg_retrieve(query,revision,vec):
    """Parallel FTS and pgvector exact nearest neighbors; RRF performed by agent."""
    if not PG:return None
    with db() as c:
        lex=execute(c,"SELECT id FROM kb_chunks WHERE revision=? AND search @@ plainto_tsquery('english',?) ORDER BY ts_rank(search,plainto_tsquery('english',?)) DESC LIMIT 10",(revision,query,query)).fetchall()
        semantic=[]
        if vec:
            v="["+",".join(map(str,vec))+"]"
            semantic=execute(c,"SELECT id FROM kb_chunks WHERE revision=? AND embedding IS NOT NULL ORDER BY embedding <=> ?::vector LIMIT 10",(revision,v)).fetchall()
        return [[x["id"] for x in lex],[x["id"] for x in semantic]]
