"""``python -m app.keys new NAME``: create an API key for the gateway.

The key and its digest are written to ``.env`` and neither is printed: the gateway compares digests,
and a client reads its key from the variable ``AIE_KEY_<NAME>``.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import tempfile
from collections.abc import Sequence
from pathlib import Path

from dotenv import dotenv_values

from app.core.config import REPO_ROOT
from app.services.auth import HASHES_VAR, LABEL, SCOPES, KeyConfigError, Scope, digest, parse_keys

_HASHES_LINE = re.compile(rf"^\s*(?:export\s+)?{HASHES_VAR}\s*=")


def variable(label: str) -> str:
    """The variable a client reads its key from."""
    return "AIE_KEY_" + label.upper().replace("-", "_")


def _write(path: Path, text: str) -> None:
    """Replace the file in one step, readable by its owner only."""
    # The temporary name ends so that git ignores it, as it does .env.
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".env-", suffix=".env.local")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w") as file:
            file.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def create(label: str, scope: Scope, env_file: Path) -> str:
    """Add a key to ``env_file``; return the name of the variable that holds it."""
    if not LABEL.match(label):
        raise KeyConfigError("A name is up to 64 letters, digits, '-' and '_'.")
    env_file = env_file.resolve()  # a link stays a link
    values = dotenv_values(env_file) if env_file.exists() else {}
    hashes = values.get(HASHES_VAR) or ""
    existing = parse_keys(hashes)
    name = variable(label)
    if any(key.label == label for key in existing) or name in values:
        raise KeyConfigError(f"There is already a key named '{label}'.")

    key = f"aie_sk_{secrets.token_urlsafe(32)}"
    entries = [part.strip() for part in hashes.split(",") if part.strip()]
    entries.append(f"{label}:{digest(key)}:{scope}")

    lines = env_file.read_text().splitlines() if env_file.exists() else []
    lines = [line for line in lines if not _HASHES_LINE.match(line)]
    lines += [f"{HASHES_VAR}={','.join(entries)}", f"{name}={key}"]
    _write(env_file, "\n".join(lines) + "\n")
    return name


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.keys", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("new", help="create a key and write it to .env")
    new.add_argument("name", help="what the key is for, such as 'ingest'")
    new.add_argument(
        "--scope",
        choices=SCOPES,
        default="infer",
        help="infer: use the models (default); admin: also stop them; metrics: read /metrics only",
    )
    new.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        name = create(args.name, args.scope, args.env_file)
    except KeyConfigError as error:
        raise SystemExit(str(error)) from None
    print(
        f"Created the {args.scope} key '{args.name}'. It is {name} in {args.env_file}; "
        "it is not shown here.\nRestart the gateway. From then on every request needs a key."
    )


if __name__ == "__main__":
    main()
