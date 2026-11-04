"""Launch the local Video-to-Mocap web studio."""
from __future__ import annotations

import argparse
import webbrowser
from threading import Timer

import uvicorn


def main():
    ap = argparse.ArgumentParser(description="Start the Video-to-Mocap Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}"
    print(f"\n  Video-to-3D-Mocap Studio running at: {url}\n")
    if not args.no_browser:
        Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run("webapp.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
