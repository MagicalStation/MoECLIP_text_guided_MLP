import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=Path(os.environ.get("MOE_SRC",ROOT.parent)).resolve()
sys.path.insert(0,str(SRC))
sys.path.insert(1,str(ROOT))
os.chdir(SRC)
RUN=SRC/"ckpt"/os.getenv("BANK_RUN","visa_v1")
RUN.mkdir(parents=True,exist_ok=True)
MODEL=ROOT/"models"/"Qwen2.5-VL-7B-Instruct"
def save(path,data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
