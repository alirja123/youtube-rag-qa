"""Check which NVIDIA NIM chat models your API key can call.

Usage:  python scripts/check_nvidia_key.py
The key is read from NVIDIA_API_KEY, or asked for without echoing it.
Each model gets a 1-token request, so this uses almost no quota.
"""

import getpass
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import list_chat_models  # noqa: E402

URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def main() -> None:
    key = (os.getenv("NVIDIA_API_KEY") or getpass.getpass("NVIDIA API key (hidden): ")).strip()
    if not key:
        sys.exit("No key given.")
    print(f"Key: {len(key)} chars, starts with 'nvapi-': {key.startswith('nvapi-')}\n")

    ok = []
    for model in list_chat_models():
        try:
            r = requests.post(
                URL,
                headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
                timeout=60,
            )
            detail = "" if r.ok else " | " + r.text.replace("\n", " ")[:120]
            print(f"{r.status_code}  {model}{detail}")
            if r.ok:
                ok.append(model)
        except requests.RequestException as e:
            print(f"ERR  {model} | {type(e).__name__}")

    print("\nWorking models:", ", ".join(ok) if ok else "none. The key itself is being rejected.")


if __name__ == "__main__":
    main()
