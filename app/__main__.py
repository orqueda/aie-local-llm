"""``python -m app``: the gateway, on the address in ``config/models.yaml``."""

import uvicorn

from app.core.catalogue import get_catalogue


def main() -> None:
    settings = get_catalogue().gateway
    if settings.port is None:
        raise SystemExit("config/models.yaml: set gateway.port")
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
