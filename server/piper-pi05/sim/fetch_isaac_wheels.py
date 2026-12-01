"""Fetch published Isaac Sim wheels with ranged GETs and verify their official hashes."""
import concurrent.futures as cf
import hashlib
import os
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import urljoin,urlsplit,unquote
import requests

class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        if tag=="a":
            self.links.append(dict(attrs).get("href",""))
def fetch(name,folder,resume=False):
    torch_version={"torch":"2.7.0","torchvision":"0.22.0","torchaudio":"2.7.0"}
    base=("https://download.pytorch.org/whl/cu128/" if name in torch_version else "https://pypi.nvidia.cn/")+name+"/"
    links=Links();links.links=[]
    r=requests.get(base,timeout=40);r.raise_for_status();links.feed(r.text)
    version=torch_version[name]+"+cu128-" if name in torch_version else "5.1.0.0-"
    ref=next(x for x in links.links if version in unquote(x) and ("cp311" in x or "py3-none-any" in x) and ("x86_64" in x or "py3-none-any" in x))
    url=urljoin(base,ref).split("#")[0]
    expected=urlsplit(ref).fragment.partition("=")[2].split("&")[0]
    final=folder/unquote(url.split("/")[-1])
    if final.exists() and hashlib.file_digest(final.open("rb"),"sha256").hexdigest()==expected: return
    temp=final.with_suffix(".part")
    with requests.get(url,headers={"Range":"bytes=0-0"},stream=True,timeout=35) as resp:
        resp.raise_for_status()
        size=int(resp.headers["Content-Range"].split("/")[-1])
    if resume:
        if not temp.exists(): return
        assert temp.stat().st_size==size
    else:
        with temp.open("wb") as f: f.truncate(size)
    def block(start):
        end=min(size,start+8*1024**2)-1
        if resume:
            with temp.open("rb") as f:
                if os.lseek(f.fileno(),start,os.SEEK_HOLE)>end: return
        for attempt in range(4):
            try:
                response=requests.get(url,headers={"Range":f"bytes={start}-{end}"},timeout=45)
                assert response.status_code==206 and response.headers.get("Content-Range")==f"bytes {start}-{end}/{size}" and len(response.content)==end-start+1
                with temp.open("r+b") as f:
                    f.seek(start); f.write(response.content)
                return
            except (requests.RequestException,AssertionError):
                if attempt==3: raise
    blocks=range(0,size,8*1024**2)
    with cf.ThreadPoolExecutor(18 if resume else 8) as pool: list(pool.map(block,reversed(blocks) if resume else blocks))
    if final.exists(): return
    with temp.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    if resume: os.link(temp,final)
    else: temp.rename(final)
    print(final.name,final.stat().st_size,flush=True)

if __name__=="__main__":
    import json
    folder=Path(sys.argv[1]);folder.mkdir(exist_ok=True,parents=True)
    packages=["isaacsim-"+row["name"] for row in json.loads(Path(sys.argv[2]).read_text())]
    with cf.ThreadPoolExecutor(3) as pool: list(pool.map(lambda n:fetch(n,folder),packages))

