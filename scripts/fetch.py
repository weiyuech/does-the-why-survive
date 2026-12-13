"""Download upstream inputs or a single verified LoRA from the research release."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
MANIFEST = json.loads((ROOT / "checkpoints/manifest.json").read_text())
URL = "https://github.com/weiyuech/does-the-why-survive/releases/download/v1.0/"
CONTROL = "SecondLookResearch/Qwen2.5-32B-instruct-mix"
UPSTREAM = {
    "control/adapter_model.safetensors": "3380a336cf50f0f19b5fa2458be0b1ec6815593be70de54f6db3281b51886e15",
    "advice/adapter_model.safetensors": "42922b73d4c8deb75f5aee3dddb88f5b930498217c762a46a0a6ef4ea76b0dd8",
    "difficult_advice/gpt-5.6-terra-first-refusal/ft_dataset.jsonl": "c5e37041dff76e4c8c3f3abc4a1e9930d6fe1cccc4bbd58d3331e80894c47e5d",
    "difficult_advice/sonnet-5-first-refusal/ft_dataset.jsonl": "14b2034d56c82d7a11e79b87fe9713e5579a063fc535c256cf647723201bb5de",
}


def check(path, digest, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected size for {path}")
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    print("Verified", path)


def upstream():
    from huggingface_hub import snapshot_download

    folder = WORK / "upstream"
    for key, name in [
        ("base", "Qwen/Qwen2.5-32B"),
        ("control", CONTROL),
        ("advice", CONTROL + "-difficult-advice-gpt-5.6-terra-3000-1ep"),
    ]:
        snapshot_download(
            name,
            local_dir=folder / key,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        )
    snapshot_download(
        "SecondLookResearch/teaching-qwen-why-data",
        repo_type="dataset",
        local_dir=folder,
        allow_patterns=[f for f in UPSTREAM if f.endswith(".jsonl")],
    )
    for path, digest in UPSTREAM.items():
        check(folder / path, digest)


def adapter(name):
    record = MANIFEST[name]
    folder = WORK / "adapters" / name
    path = folder / "adapter_model.safetensors"
    config = ROOT / "checkpoints" / name / "adapter_config.json"
    if folder.exists():
        check(path, record["sha256"], record["bytes"])
        if (folder / config.name).read_bytes() != config.read_bytes():
            raise ValueError("Unexpected config")
        return
    tmp = folder.with_name(name + ".partial")
    tmp.mkdir(parents=True)
    try:
        req = Request(
            URL + record["file"], headers={"User-Agent": "research-reproduction"}
        )
        with (
            urlopen(req, timeout=120) as stream,
            (tmp / path.name).open("xb") as output,
        ):
            shutil.copyfileobj(stream, output, 1 << 20)
        check(tmp / path.name, record["sha256"], record["bytes"])
        shutil.copyfile(config, tmp / config.name)
        tmp.rename(folder)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("item", choices=["upstream", *MANIFEST])
    args = p.parse_args()
    if args.item == "upstream":
        upstream()
    else:
        adapter(args.item)
