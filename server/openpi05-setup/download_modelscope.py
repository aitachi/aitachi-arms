import base64
import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import urllib.parse
import urllib.request

prefix = "checkpoints/pi05_libero/"
url = "https://storage.googleapis.com/storage/v1/b/openpi-assets/o"
query = urllib.parse.urlencode({"prefix": prefix, "fields": "nextPageToken,items(name,size,md5Hash)"})
with urllib.request.urlopen(f"{url}?{query}", timeout=30) as response:
    listing = json.load(response)
assert not listing.get("nextPageToken") and listing.get("items"), listing
root = pathlib.Path("/root/autodl-tmp/openpi05-cache")

def download(item):
    key = item["name"]
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if target.exists():
        candidate = target
    else:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "20", "--retry-all-errors", "--connect-timeout", "15",
             "--speed-time", "60", "--speed-limit", "256", "-C", "-", "-o",
             str(part), "https://modelscope.cn/models/PommesPeter/openpi-assets/resolve/master/" + urllib.parse.quote(key.removeprefix("checkpoints/"))],
            check=True,
        )
        candidate = part
    assert candidate.stat().st_size == int(item["size"]), key
    with candidate.open("rb") as contents:
        checksum = base64.b64encode(hashlib.file_digest(contents, "md5").digest()).decode()
    assert checksum == item["md5Hash"], key
    if candidate == part:
        part.rename(target)
    print(f"Verified {key} ({item['size']} bytes)", flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as workers:
    list(workers.map(download, listing["items"]))
print(f"Checkpoint verified: {len(listing['items'])} files", flush=True)
