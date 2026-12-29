"""Fetch only the public checkpoint and its tokenizer, never remote model code."""
from pathlib import Path
import hashlib, time, requests, argparse

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "model"
REV = "75749a7fe5025062f6aec0ea0129024a036de415"
FILES = {
    "model.safetensors": (435610452, "f42cc741599df99c9bd8a475322cb18ff42fb3a53a81e0b21f348df6fa670327"),
    "config.json": (952, "f577fcbfe9354329e5be4f9618f123216505be55"),
    "tokenizer.json": (711819, "848c3bc66b38e555d5758b8eb47310397cb1e21c"),
    "tokenizer_config.json": (1434, "c03b747154a9d515798ad2502de7ef0c8fd5b2b2"),
    "added_tokens.json": (21, "191cc36c8756d2fa84bffe6450dc0908815ba70f"),
    "vocab.txt": (231508, "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    "special_tokens_map.json": (695, "9bbecc17cabbcbd3112c14d6982b51403b264bfa"),
}

def verify(file, name):
    length, ref = FILES[name]
    if file.stat().st_size != length:
        raise ValueError(f"Size mismatch {name}")
    obj = hashlib.sha256() if len(ref) == 64 else hashlib.sha1(f"blob {length}\0".encode())
    with file.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            obj.update(block)
    if obj.hexdigest() != ref:
        raise ValueError(f"Hash mismatch {name}")

def fetch(target):
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        file = target/name
        if not file.exists():
            for i in range(3):
                try:
                    url = f"https://huggingface.co/webis/set-encoder-base/resolve/{REV}/{name}"
                    part = target/(name+".part")
                    with requests.get(url, timeout=(15,80), stream=True) as r:
                        r.raise_for_status()
                        with part.open("wb") as f:
                            for block in r.iter_content(2**20):
                                f.write(block)
                    verify(part, name)
                    part.rename(file)
                    break
                except (requests.RequestException, ValueError) as e:
                    print(name, i, type(e).__name__, flush=True)
                    if i == 2:
                        raise RuntimeError(f"Download failed for {name}") from None
                    time.sleep(2+i)
        verify(file, name)
        print("verified", name, file.stat().st_size, flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--target", type=Path, default=WEIGHTS)
    fetch(p.parse_args().target)
