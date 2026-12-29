"""Bundle a local long-tts voice and WebAssembly engine into one offline page."""
import argparse
import base64
import hashlib
import html
import re
from pathlib import Path

web = Path(__file__).resolve().parent
root = web.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("voice", type=Path, help="voice.bin or the official long-tts.html")
parser.add_argument("--wasm", type=Path, default=web / "long.wasm")
parser.add_argument("--out", type=Path, default=Path("long-tts.html"))
args = parser.parse_args()
data = args.voice.read_bytes()
if args.voice.suffix.lower() == ".html":
    found = re.search(rb"model:'([A-Za-z0-9+/=]+)'", data)
    if not found:
        parser.error("No embedded voice found")
    data = base64.b64decode(found.group(1), validate=True)
if hashlib.sha256(data).hexdigest() != "8e74eaec2f4bc29740e75d79397170ce31d888a0af2cd716a15f27872742af81":
    parser.error("Expected the long-tts 1.0 browser voice")
if args.out.resolve() in [args.wasm.resolve(), args.voice.resolve()]:
    parser.error("Select a different output path")

def encode(buf):
    return base64.b64encode(buf).decode("ascii")

clips = []
for key, text, style in [
    ("FP16-mixed", "你回来啦，先坐下歇一会儿吧。", "明快 → 轻柔 · Python"),
    ("airport", "去机场需要在哪里换车？", "出行问答 · nova 15"),
    ("nova15", "请不要取消订单，把时间改到明天下午三点半。", "改签请求 · nova 15"),
]:
    wav = encode((root / "samples" / (key + ".wav")).read_bytes())
    clips.append(f'<article><small>{style}</small><br><b>{text}</b>'
                 f'<audio controls preload="metadata" aria-label="{text}" '
                 f'src="data:audio/wav;base64,{wav}"></audio></article>')
notices = [root / "NOTICE", root / "THIRD_PARTY_NOTICES.md", root / "Apache-2.0.txt",
           *sorted(root.glob("*-MIT.txt")), web / "LLVM-LICENSE.txt"]
page = (web / "template.html").read_text(encoding="utf-8")
page = page.replace("@clips@", "".join(clips))
page = page.replace("@notices@", html.escape("\n".join(p.read_text(encoding="utf-8") for p in notices)))
page = page.replace("@worker@", (web / "worker.js").read_text(encoding="utf-8"))
page = page.replace("@wasm@", encode(args.wasm.read_bytes()))
page = page.replace("@model@", encode(data))
args.out.write_text(page, encoding="utf-8")
