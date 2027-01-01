"""Command line for the model containers.

uv run python -m app.aux_models fetch NAME... [--dry-run]
uv run python -m app.aux_models up NAME... [--force]
uv run python -m app.aux_models check [NAME...] | list | status | wait | down

Models and their memory needs are in config/models.yaml.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from dotenv import load_dotenv

from app.aux_models.config import Options, Server, resolve
from app.aux_models.launcher import GONE, Launcher, LauncherError
from app.core.catalogue import Catalogue, get_catalogue
from app.core.config import REPO_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.aux_models",
        description="Start and stop models. Any mix may run, as long as it fits in memory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download what models need; starts nothing")
    fetch.add_argument("names", nargs="+", metavar="NAME", help="see list")
    fetch.add_argument("--model", help="another checkpoint with this entry's kind of server")
    fetch.add_argument("--revision", help="another revision than the entry's")
    fetch.add_argument("--gguf", help="another file, for a llama.cpp entry")
    fetch.add_argument("--image", help="another engine image than the entry's")
    fetch.add_argument("--dry-run", action="store_true", help="only say what would be fetched")

    up = sub.add_parser("up", help="start models one after another, if they fit")
    up.add_argument("names", nargs="*", metavar="NAME", help="see list")
    up.add_argument("--force", action="store_true", help="start even if it does not fit")
    up.add_argument("--memory", type=float, help="GPU memory in GiB instead of the file's")
    up.add_argument("--max-model-len", type=int, help="longest request, in tokens")
    up.add_argument("--port", type=int, help="another port")
    up.add_argument(
        "--tcp",
        action="store_true",
        help="a loopback port for a model that would use a Unix socket; it then has a network",
    )
    up.add_argument("--model", help="another checkpoint with this entry's kind of server")
    up.add_argument("--text-only", action="store_true", help="no image input (embed, rerank)")
    up.add_argument("--no-wait", action="store_true", help="return once the container starts")
    up.add_argument("--timeout", type=float, default=600, help="seconds to wait for readiness")
    up.add_argument(
        "--queue-timeout", type=float, default=3600, help="seconds to wait for its turn"
    )
    up.add_argument("--dry-run", action="store_true", help="print the Compose files only")
    # For the docker/*/run.sh wrappers.
    up.add_argument("--default", help=argparse.SUPPRESS)
    up.add_argument("--env-prefix", help=argparse.SUPPRESS)

    check = sub.add_parser("check", help="show free memory; with names, whether they fit")
    check.add_argument("names", nargs="*", metavar="NAME")

    for name, text in (("down", "stop models"), ("wait", "wait until started models answer")):
        command = sub.add_parser(name, help=text)
        command.add_argument("names", nargs="+", metavar="NAME", help="model names, or all")
        if name == "wait":
            command.add_argument("--timeout", type=float, default=600)

    sub.add_parser("status", help="show running containers, their models and GPU memory")
    sub.add_parser("list", help="list the models in config/models.yaml")
    return parser


def _servers(catalogue: Catalogue, args: argparse.Namespace) -> list[Server]:
    named = bool(args.names)
    names = args.names or ([args.default] if args.default else [])
    if not names:
        raise ValueError("name a model; see list")
    options = Options(
        port=args.port,
        memory_gib=args.memory,
        max_model_len=args.max_model_len,
        model=args.model,
        text_only=args.text_only,
        tcp=args.tcp,
    )
    single = (args.port, args.memory, args.max_model_len, args.model)
    if len(names) > 1 and any(v is not None for v in single):
        raise ValueError("--port, --memory, --max-model-len and --model take a single model")
    servers = [
        resolve(
            catalogue,
            name,
            options=options,
            env=os.environ,
            env_prefix=args.env_prefix,
            named=named,
        )
        for name in names
    ]
    for server in servers:
        for variable in server.ignored:
            print(f"{variable} is ignored: {server.name} was asked for", file=sys.stderr)
    return servers


def _to_fetch(catalogue: Catalogue, args: argparse.Namespace) -> list[Server]:
    other = args.model or args.revision or args.gguf or args.image
    if len(args.names) > 1 and other:
        raise ValueError("--model, --revision, --gguf and --image take a single model")
    options = Options(
        model=args.model,
        revision=args.revision,
        gguf=args.gguf,
        image=args.image,
        # An unlisted model needs a memory figure to start, not to be downloaded.
        memory_gib=1.0 if args.model or args.gguf else None,
    )
    return [resolve(catalogue, n, options=options, env=os.environ) for n in args.names]


def _pinned(catalogue: Catalogue) -> dict[str, set[str | None]]:
    """Each repository's revisions in the catalogue."""
    pinned: dict[str, set[str | None]] = {}
    for entry in catalogue.models.values():
        pinned.setdefault(entry.model, set()).add(entry.revision)
        if base := entry.base_model:
            pinned.setdefault(base.model, set()).add(base.revision)
    return pinned


def _named(names: Sequence[str]) -> list[str] | None:
    """``None`` for all. A name need not be in the file: an unlisted model can be running."""
    return None if "all" in names else list(names)


def run(args: argparse.Namespace, catalogue: Catalogue, launcher: Launcher) -> None:
    if args.command == "list":
        width = max(len(name) for name in catalogue.models)
        for name, entry in catalogue.models.items():
            port = "socket" if entry.unix_socket else str(entry.port or "-")
            print(f"{name:{width}}  {entry.role:8}  {port:6}  {entry.description}")
    elif args.command == "status":
        print("\n".join(launcher.status()))
    elif args.command == "check":
        servers = [resolve(catalogue, n, env=os.environ) for n in args.names]
        print("\n".join(launcher.check(servers)))
    elif args.command == "fetch":
        if not os.environ.get("HF_TOKEN"):
            print(
                "Warning: HF_TOKEN is not set; Hugging Face downloads are unauthenticated "
                "and slower.",
                file=sys.stderr,
            )
        launcher.fetch(_to_fetch(catalogue, args), pinned=_pinned(catalogue), dry_run=args.dry_run)
    elif args.command == "up":
        servers = _servers(catalogue, args)
        if args.dry_run:
            print("---\n".join(launcher.render(s) for s in servers), end="")
            try:  # beside the files, so that the output can still be used
                print("\n".join(launcher.check(servers)), file=sys.stderr)
            except LauncherError as exc:
                print(f"memory was not checked: {exc}", file=sys.stderr)
            return
        launcher.up(
            servers,
            force=args.force,
            wait=not args.no_wait,
            timeout_s=args.timeout,
            queue_timeout_s=args.queue_timeout,
        )
    elif args.command == "down":
        if not launcher.down(_named(args.names)):
            print("Nothing to stop.")
    else:
        found = launcher.containers(_named(args.names))
        running = [c for c in found if c.state not in GONE]
        if not running:
            raise LauncherError("nothing to wait for; start it with up")
        for container in running:
            if container.at is None:
                raise LauncherError(f"{container.name} has neither a port nor a socket")
            launcher.wait(container.name, container.at, args.timeout)


def main(argv: list[str] | None = None, launcher: Launcher | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        catalogue = get_catalogue()
        cache_dir = os.environ.get("NEMOTRON_CACHE_DIR") or catalogue.cache_dir
        run(
            args,
            catalogue,
            launcher
            or Launcher(
                cache_dir,
                reserve_gib=catalogue.memory.reserve_gib,
                socket_dir=catalogue.socket_dir,
                compose_dir=catalogue.compose_dir,
            ),
        )
    except (LauncherError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; a container that was already started keeps running", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    # Variables already in the environment win over .env.
    load_dotenv(REPO_ROOT / ".env")
    raise SystemExit(main())
