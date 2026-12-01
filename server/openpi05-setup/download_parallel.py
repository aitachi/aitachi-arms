import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.parse

root = Path("/root/autodl-tmp/openpi05-cache")
prefix = "checkpoints/pi05_libero/"
query = urllib.parse.urlencode({"prefix": prefix, "fields": "nextPageToken,items(name,size,md5Hash)"})
listing = json.loads(subprocess.check_output([
    "curl", "-fsSL", "--retry", "5", "--max-time", "25",
    f"https://storage.googleapis.com/storage/v1/b/openpi-assets/o?{query}",
]))
assert not listing.get("nextPageToken") and listing.get("items"), listing
chunk_size = 16 * 1024 * 1024

def download_chunk(url, start, end, path):
    length = end - start + 1
    if path.exists() and path.stat().st_size == length:
        return path
    temp = path.with_suffix(".tmp")
    subprocess.run([
        "curl", "-fsSL", "--retry", "6", "--retry-all-errors", "--connect-timeout", "12",
        "--speed-time", "30", "--speed-limit", "2048", "--max-time", "105",
        "--range", f"{start}-{end}", "-o", str(temp), url,
    ], check=True)
    assert temp.stat().st_size == length, (path, length, temp.stat().st_size)
    temp.rename(path)
    return path

def download(item, workers):
    key, size = item["name"], int(item["size"])
    target = root / key
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    parts = target.with_suffix(".chunks")
    if not target.exists():
        parts.mkdir(exist_ok=True)
        offset = partial.stat().st_size if partial.exists() else 0
        ranges = range(offset, size, chunk_size)
        url = "https://storage.googleapis.com/openpi-assets/" + urllib.parse.quote(key)
        futures = [workers.submit(download_chunk, url, start, min(start + chunk_size, size) - 1,
                                  parts / str(start)) for start in ranges]
        for future in as_completed(futures):
            future.result()
        with partial.open("ab") as stream:
            for future in futures:
                with future.result().open("rb") as chunk:
                    shutil.copyfileobj(chunk, stream)
    candidate = target if target.exists() else partial
    assert candidate.stat().st_size == size, (key, candidate.stat().st_size)
    with candidate.open("rb") as stream:
        checksum = base64.b64encode(hashlib.file_digest(stream, "md5").digest()).decode()
    assert checksum == item["md5Hash"], key
    if candidate == partial:
        partial.rename(target)
        shutil.rmtree(parts)
    print(f"Verified {key} ({size} bytes)", flush=True)

with ThreadPoolExecutor(max_workers=48) as workers, ThreadPoolExecutor(max_workers=16) as objects:
    # Give all the large objects parallel transfers.
    # Queue at most a few chunks per object at a time.
    def with_window(item):
        class Window:
            submitted = []
            def submit(self, func, *args):
                if len(self.submitted) >= 7:
                    self.submitted.pop(0).result()
                future = workers.submit(func, *args)
                self.submitted.append(future)
                return future
        download(item, Window())
    list(objects.map(with_window, listing["items"]))
print(f"Checkpoint verified: {len(listing['items'])} files", flush=True)
