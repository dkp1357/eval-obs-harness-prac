"""CLI entrypoints for the harness API and dataset tooling."""

from __future__ import annotations

import argparse
import asyncio
import sys

from .config import get_settings


def api_main() -> None:
    import uvicorn

    get_settings()
    uvicorn.run(
        "eval_obs_harness.api:app",
        host="0.0.0.0",
        port=8000,
        log_config=None,
        workers=1,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="eval-obs-harness")
    sub = parser.add_subparsers(dest="command", required=True)

    api = sub.add_parser("api", help="run the FastAPI harness service")
    api.add_argument("--host", default="0.0.0.0")
    api.add_argument("--port", type=int, default=8000)

    sub.add_parser("init-db", help="create database tables")
    sub.add_parser("validate", help="validate golden datasets").add_argument(
        "paths", nargs="*", default=None
    )

    args = parser.parse_args(argv)
    if args.command == "api":
        import uvicorn

        uvicorn.run("eval_obs_harness.api:app", host=args.host, port=args.port, log_config=None)
    elif args.command == "init-db":
        from .db import Database

        settings = get_settings()

        async def _run() -> None:
            db = Database(settings.database_url)
            await db.init()
            await db.dispose()

        asyncio.run(_run())
        print("database initialised")
    elif args.command == "validate":
        from .dataset import load_dataset_file

        paths = args.paths or [str(p) for p in get_settings().data_dir.glob("golden_*.jsonl")]
        failed = False
        for path in paths:
            try:
                cases = load_dataset_file(path)
            except Exception as exc:
                failed = True
                print(f"FAIL {path}: {exc}")
                continue
            domains = {c.domain for c in cases}
            print(f"OK   {path}: {len(cases)} cases, domains={sorted(domains)}")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
