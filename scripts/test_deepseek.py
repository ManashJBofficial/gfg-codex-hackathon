"""Send one synthetic JPEG to DeepSeek and verify its JSON and visual answer."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
import argparse
import base64
from io import BytesIO
import json
import os
import secrets
from time import perf_counter

import httpx
from PIL import Image, ImageDraw


MODEL = "deepseek-flash"
URL = "https://api.deepseek.com/chat/completions"


def synthetic_jpeg():
    digit = str(secrets.randbelow(9) + 1)
    image = Image.new("RGB", (120, 160), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 80), digit, fill="black", anchor="mm")
    image = image.resize((480, 640), Image.Resampling.NEAREST)
    with BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=95)
        return digit, base64.b64encode(buffer.getvalue()).decode("ascii")


def acceptance_request(key, payload):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from backend.config import DEEPSEEK_URL, Settings
    from backend.reasoner import Reasoner
    from backend.store import Store
    from scripts.video_reliability_http import WORK

    os.environ["VIDEO_ACCEPTANCE_LEDGER"] = str(WORK/"provider-budget.sqlite3")
    settings = Settings(provider="deepseek", reasoner_url=DEEPSEEK_URL, reasoner_model=MODEL,
                        api_key=key, cloud_enabled=True, timeout=20)
    with TemporaryDirectory(dir=WORK,prefix="provider-synthetic-") as folder:
        reasoner=Reasoner(settings,Store(Path(folder)/"synthetic.sqlite3"))
        try:
            return reasoner._post(payload)
        finally:
            reasoner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", action="store_true", help="Use the existing bounded acceptance ledger.")
    args = parser.parse_args()
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if args.acceptance:
        from scripts.diagnose_day7_knowledge import api_key

        key = api_key()
    print(f"Requested model: {MODEL}")
    if not key:
        print("Error: DEEPSEEK_API_KEY is missing.")
        return 1
    expected, image = synthetic_jpeg()
    payload = {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "max_tokens": 128,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": 'Read the single digit in the image. Return a JSON object like {"digit":"0"} with the digit you actually see.'},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        ]}],
    }
    started = perf_counter()
    try:
        if args.acceptance:
            response = acceptance_request(key,payload)
        else:
            with httpx.Client(timeout=httpx.Timeout(30.0, connect=8.0),
                              follow_redirects=False, trust_env=False) as client:
                response = client.post(URL, headers={"Authorization": f"Bearer {key}"}, json=payload)
    except (httpx.RequestError, RuntimeError) as exc:
        print(f"HTTP result: no response\nRequest latency: {perf_counter() - started:.2f} s")
        print(f"Error: {type(exc).__name__}")
        return 1
    print(f"HTTP result: {response.status_code}")
    print(f"Request latency: {perf_counter() - started:.2f} s")
    if not response.is_success:
        print("Error: DeepSeek rejected the request. Check credentials, quota, or service status.")
        return 1
    try:
        envelope = response.json()
        content = envelope["choices"][0]["message"]["content"]
        print(f"Returned model: {str(envelope.get('model', 'unavailable')).replace(key, '[redacted]')}")
        print(f"Token usage: {json.dumps(envelope.get('usage')).replace(key, '[redacted]')}")
        print(f"Returned answer: {str(content).replace(key, '[redacted]')}")
        result = json.loads(content)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        print("JSON validation: FAIL\nError: missing or invalid JSON content.")
        return 1
    valid = (isinstance(result, dict) and result.keys() == {"digit"}
             and isinstance(result["digit"], str) and result["digit"] in "123456789"
             and len(result["digit"]) == 1)
    matched = valid and result["digit"] == expected
    print(f"JSON validation: {'PASS' if valid else 'FAIL'}")
    print(f"Image understanding: {'PASS' if matched else 'FAIL'} (expected digit {expected})")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
