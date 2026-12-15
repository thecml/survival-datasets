import socket
from typing import Any, NoReturn

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any) -> NoReturn:
        raise AssertionError("Data sets should be available without a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
