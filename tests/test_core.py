import os,unittest,json,tempfile,io
from pathlib import Path
os.environ["SQLITE_PATH"]=str(Path(tempfile.mkdtemp())/"test.sqlite3")
os.environ["DATABASE_URL"]=""
os.environ["CAREERCOMPASS_KB_PATH"]=str(Path(tempfile.mkdtemp())/"no_private_kb.json")
os.environ["GEMINI_FDE_TALENT_HUNT_KEY"]=""
os.environ["ALUMNX_MCP_URL"]=""
from backend import agent,store
from backend.main import app
from fastapi.testclient import TestClient
from docx import Document
class Tests(unittest.TestCase):
 def test_atomic_rows(self):
  c=next(x for x in agent.KB["chunks"] if x["id"]=="KB-001")
  self.assertIn("Basic",c["text"]);self.assertIn("INR 1000",c["text"]);self.assertNotIn("INR 2500",c["text"])
 def test_vector_shape(self):self.assertTrue(agent.DEMO_KB);self.assertEqual(agent.VECTORS,[])
 def test_lexical_fees(self):
  ids=[x["id"] for x in agent.retrieve("Bridge course Basic fee")]
  self.assertTrue("KB-001" in ids)
 def test_numeric_gate(self):
  rows=[x for x in agent.KB["chunks"] if x["id"]=="KB-001"]
  self.assertTrue(agent.gate({"answer":"The synthetic Basic plan costs INR 1000.","citations":["KB-001"]},rows))
  self.assertFalse(agent.gate({"answer":"The synthetic Basic plan costs INR 99000.","citations":["KB-001"]},rows))
  self.assertFalse(agent.gate({"answer":"The synthetic Basic plan costs INR 1000.","citations":["KB-999"]},rows))
 def test_pii(self):
  self.assertNotIn("person@example.org",agent.redact("person@example.org 9999999999"))
  self.assertNotIn("9999999999",agent.redact("person@example.org 9999999999"))
 def test_ranking(self):
  jobs=[{"id":"x","title":"Backend Python Engineer","company":"Fixture A","location":"Hyderabad","description":"Python FastAPI Docker SQL","experience":"0-1 years","url":"https://example.org/a","status":"open"},{"id":"y","title":"Frontend Senior","company":"Fixture B","location":"Pune","description":"React C++","experience":"5 years","url":"https://example.org/b","status":"open"}]
  p={"skills":["Python","FastAPI","Docker","SQL"],"role":"Backend Python","location":"Hyderabad","months_full_time":0,"months_internship":6,"qualification":"B.Tech"}
  ranked=agent.rank_jobs(jobs+jobs,p,"backend")
  self.assertEqual(len(ranked),1);self.assertEqual(ranked[0]["id"],"x")
 def test_no_post_tool(self):
  fake={"name":"search_jobs_by_keyword","inputSchema":{"properties":{"keyword":{"type":"string"}},"required":["keyword"]}}
  self.assertEqual(agent._args(fake,"keyword","Python",{}),{"keyword":"Python"})
  bad={"inputSchema":{"properties":{"secret":{"type":"string"}},"required":["secret"]}}
  with self.assertRaises(RuntimeError):agent._args(bad,"keyword","Python",{})
 def test_resume_and_isolation(self):
  with TestClient(app) as c, TestClient(app) as d:
   c.get("/api/session");d.get("/api/session");cid=c.post("/api/conversations").json()["id"]
   self.assertEqual(d.get("/api/conversations/"+cid).status_code,404)
   doc=Document();doc.add_paragraph("Sample Candidate. B.Tech. Python FastAPI SQL Docker. Internship.")
   f=io.BytesIO();doc.save(f);f.seek(0)
   r=c.post("/api/conversations/"+cid+"/resume",files={"file":("fixture.docx",f,"application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
   self.assertEqual(r.status_code,200);self.assertIn("Python",r.json()["profile"]["skills"])
   r=c.post("/api/conversations/"+cid+"/chat",json={"query":"Bridge Basic fee"})
   self.assertEqual(r.status_code,200)
   payload=[json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")][-1]
   self.assertEqual(payload["metadata"]["mode"],"synthetic demo")
   self.assertIn("Synthetic demonstration",payload["content"])
   self.assertEqual(c.put("/api/messages/"+payload["id"]+"/feedback",json={"rating":"happy"}).status_code,200)
   self.assertEqual(c.get("/api/analytics").json()["human_feedback"],{"happy":1})
   self.assertEqual(c.delete("/api/conversations/"+cid).status_code,200);self.assertEqual(c.get("/api/conversations/"+cid).status_code,404)
if __name__=="__main__":unittest.main()
