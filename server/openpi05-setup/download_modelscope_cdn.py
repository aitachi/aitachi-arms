import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import quote, urlencode

base = Path(__file__).resolve().parent
root = base.parent / "openpi05-cache"
prefix = "checkpoints/pi05_libero/"
mirror = "https://modelscope.cn/models/PommesPeter/openpi-assets/resolve/master/"
api_ips = ("39.99.133.195", "47.92.141.220")
cdn_ips = ("106.38.254.82", "106.38.254.81", "106.38.254.80", "106.38.254.66")
chunk_size = 128 * 1024 * 1024


def manifest():
    cached = base / "upstream-checkpoint.json"
    if cached.exists():
        return json.loads(cached.read_text())["items"]
    query = urlencode({"prefix": prefix, "fields": "nextPageToken,items(name,size,md5Hash)"})
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "8", "--retry-all-errors", "--max-time", "30",
        f"https://storage.googleapis.com/storage/v1/b/openpi-assets/o?{query}",
    ])
    listing = json.loads(data)
    assert not listing.get("nextPageToken") and len(listing["items"]) == 16, listing
    cached.write_bytes(data)
    return listing["items"]


def resolve_url(key):
    path = mirror + quote(key.removeprefix("checkpoints/"))
    for attempt in range(16):
        args = ["curl", "-fsS", "--connect-timeout", "6", "--max-time", "10", "--range", "0-0",
                "--output", "/dev/null", "--write-out", "%{redirect_url}"]
        if attempt % 3 < 2:
            args.extend(["--resolve", f"modelscope.cn:443:{api_ips[attempt % 3]}"])
        result = subprocess.run([*args, path], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.startswith("https://cdn-lfs-cn-1.modelscope.cn/"):
            return result.stdout
        time.sleep(min(attempt + 1, 6))
    raise RuntimeError(f"Could not resolve ModelScope object: {key}")


def download_chunk(cdn_url, folder, start, end, number):
    part = folder / f"{start}.part"
    size = end - start + 1
    for attempt in range(24):
        offset = part.stat().st_size if part.exists() else 0
        assert offset <= size
        if offset == size:
            return part
        temp = part.with_suffix(".incoming")
        temp.unlink(missing_ok=True)
        ip = cdn_ips[(number + attempt) % len(cdn_ips)]
        result = subprocess.run([
            "curl", "-fsS", "--resolve", f"cdn-lfs-cn-1.modelscope.cn:443:{ip}",
            "--connect-timeout", "7", "--max-time", "105", "--speed-limit", "32768",
            "--speed-time", "20", "--range", f"{start + offset}-{end}", "--output", str(temp),
            "--write-out", "%{http_code}", cdn_url,
        ], capture_output=True, text=True)
        if result.stdout == "206" and temp.is_file():
            length = temp.stat().st_size
            assert length <= size - offset, (part, length)
            with part.open("ab") as stream, temp.open("rb") as source:
                shutil.copyfileobj(source, stream)
            if offset + length == size:
                temp.unlink()
                print(f"Range complete: {folder.name} {start}-{end}", flush=True)
                return part
        temp.unlink(missing_ok=True)
        time.sleep(min(attempt + 1, 5))
    raise RuntimeError(f"Range download stalled: {folder.name} {start}-{end}")


def verify(item, file):
    import google_crc32c
    assert file.stat().st_size == int(item["size"]), file
    crc = google_crc32c.Checksum()
    digest = hashlib.sha256() if "sha256" in item else hashlib.md5()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            crc.update(chunk)
            digest.update(chunk)
    assert base64.b64encode(crc.digest()).decode() == item["crc32c"], f"CRC32C mismatch: {file}"
    if "sha256" in item:
        assert digest.hexdigest() == item["sha256"], f"SHA256 mismatch: {file}"
    else:
        assert base64.b64encode(digest.digest()).decode() == item["md5Hash"], f"MD5 mismatch: {file}"


def download(item, pool):
    key, size = item["name"], int(item["size"])
    target = root / key
    if target.exists():
        verify(item, target)
        return
    partial = target.with_suffix(".part")
    start = partial.stat().st_size if partial.exists() else 0
    folder = target.with_suffix(".cdn")
    folder.mkdir(exist_ok=True)
    cdn_url = resolve_url(key)
    jobs = [pool.submit(download_chunk, cdn_url, folder, offset, min(offset + chunk_size, size) - 1, i)
            for i, offset in enumerate(range(start, size, chunk_size))]
    for job in jobs:
        job.result()
    merged = target.with_suffix(".merged")
    with merged.open("wb") as stream:
        if partial.exists():
            with partial.open("rb") as source:
                shutil.copyfileobj(source, stream)
        for job in jobs:
            with job.result().open("rb") as source:
                shutil.copyfileobj(source, stream)
    verify(item, merged)
    merged.rename(target)
    partial.unlink(missing_ok=True)
    shutil.rmtree(folder)
    print(f"Verified {key} ({size} bytes)", flush=True)


if __name__ == "__main__":
    entries = manifest()
    if sys.argv[1:] == ["--promote-ready"]:
        for item in entries:
            target = root / item["name"]
            if target.exists():
                continue
            for candidate in (target.with_suffix(".merged"), target.with_suffix(".part")):
                if candidate.exists() and candidate.stat().st_size == int(item["size"]):
                    verify(item, candidate)
                    candidate.rename(target)
                    print(f"Verified and published {item['name']} ({item['size']} bytes)", flush=True)
                    break
    elif sys.argv[1:] == ["--ready"]:
        sys.exit(0 if all((root / item["name"]).is_file() and
                          (root / item["name"]).stat().st_size == int(item["size"]) for item in entries) else 1)
    elif sys.argv[1:] == ["--verify-all"]:
        for item in entries:
            verify(item, root / item["name"])
        print("Checkpoint verified: 16 files", flush=True)
    else:
        selected = [item for item in entries if item["name"].rsplit("/", 1)[-1] in sys.argv[1:]]
        assert len(selected) == len(sys.argv[1:]) > 0
        with ThreadPoolExecutor(max_workers=6) as pool, ThreadPoolExecutor(max_workers=len(selected)) as shards:
            list(shards.map(lambda item: download(item, pool), selected))
