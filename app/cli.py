"""Terminal interface (works fully offline).  python -m app.cli ingest a.pdf b.docx | ask "q" | chat | docs"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .deps import get_engine


def _print(res: dict) -> None:
    print(f"\n{res['answer']}\n")
    if res["grounded"]:
        print(f"confidence: {res['confidence_label']} ({res['confidence']})")
        for c in res["citations"]:
            print(f"  [{c['n']}] {c['label']}")
    if res.get("warning"):
        print(f"! {res['warning']}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="documind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("docs")
    i = sub.add_parser("ingest"); i.add_argument("paths", nargs="+")
    a = sub.add_parser("ask"); a.add_argument("question")
    sub.add_parser("chat")
    args = ap.parse_args()
    e = get_engine()
    if args.cmd == "docs":
        for d in e.store.list_documents():
            print(f"{d['name']:40s} {d['pages']:>5} pages {d['chunks']:>6} chunks")
    elif args.cmd == "ingest":
        for p in args.paths:
            print(e.ingest_file(Path(p), progress=lambda st, pct: print(f"  {st} {pct}%", end="\r")))
    elif args.cmd == "ask":
        _print(e.ask(args.question, "cli"))
    else:
        print("DocuMind chat - Ctrl-D to quit")
        while True:
            try:
                q = input("\nyou> ").strip()
            except EOFError:
                sys.exit(0)
            if q:
                _print(e.ask(q, "cli"))


if __name__ == "__main__":
    main()
