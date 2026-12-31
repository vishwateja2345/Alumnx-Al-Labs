import os,json,sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
import httpx
load_dotenv('.env')
k=os.environ['GEMINI_FDE_TALENT_HUNT_KEY'];base=os.environ['GEMINI_BASE_URL']
try:
 u=httpx.get(base+'/v1/usage',headers={'Authorization':'Bearer '+k},timeout=25)
 print('Usage HTTP',u.status_code,flush=True)
 if u.status_code==200:
  body=u.json(); print('Usage numeric fields:',{a:v for a,v in body.items() if isinstance(v,(int,float,bool))},flush=True)
except Exception as e: print('Usage check:',type(e).__name__,flush=True)
try:
 client=genai.Client(api_key=k,http_options={'base_url':base})
 r=client.models.generate_content(model='gemini-3.1-flash-lite',contents='Return only the word READY. This is a synthetic connectivity test.',config=types.GenerateContentConfig(max_output_tokens=32,temperature=0))
 print('Model result:',r.text,flush=True)
 print('Tokens:',r.usage_metadata.prompt_token_count,r.usage_metadata.candidates_token_count,flush=True)
 from pathlib import Path
 kb_path=Path(os.getenv('CAREERCOMPASS_KB_PATH') or 'data/kb.json')
 if not kb_path.is_file(): raise RuntimeError('Place your authorized private corpus at data/kb.json first')
 data=json.load(kb_path.open()); chunks=data['chunks']; vectors=[]
 for i in range(0,len(chunks),50):
  x=client.models.embed_content(model='gemini-embedding-001',contents=[c['section']+' '+c['text'] for c in chunks[i:i+50]],config=types.EmbedContentConfig(output_dimensionality=768,task_type='RETRIEVAL_DOCUMENT'))
  vectors.extend([e.values for e in x.embeddings]); print('Embedding batch',i,len(x.embeddings),flush=True)
 assert len(vectors)==len(chunks) and all(len(v)==768 for v in vectors)
 json.dump({'revision':data['revision'],'model':'gemini-embedding-001','vectors':vectors},open(os.getenv('CAREERCOMPASS_VECTOR_PATH') or str(kb_path.with_name('vectors.json')),'w'))
 print('Wrote indexed embeddings:',len(vectors),flush=True)
except Exception as e:
 print('Provider error:',type(e).__name__,str(e)[:350].replace(k,'[redacted]'),flush=True)
 sys.exit(1)
