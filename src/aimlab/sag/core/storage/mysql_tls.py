"""Strict TLS connections for optional MySQL-protocol drivers."""

from __future__ import annotations

import ssl
import struct
from collections.abc import Awaitable, Callable
from typing import Any

import aiomysql
import pymysql
from pymysql.charset import charset_by_name
from pymysql.connections import MAX_PACKET_LEN
from pymysql.constants import CLIENT

from aimlab.sag.exceptions import ConfigError


def _require_tls(capabilities: int) -> None:
    # aiomysql and older PyMySQL versions can continue in cleartext when the
    # server omits CLIENT_SSL. Check the actual greeting before authentication.
    if not capabilities & CLIENT.SSL:
        raise pymysql.OperationalError(2026, "SQL TLS is required but unavailable on the server")


class TLSConnection(pymysql.Connection):
    def _request_authentication(self) -> None:
        _require_tls(self.server_capabilities)
        super()._request_authentication()


class _AsyncTLSConnection(aiomysql.Connection):
    _ssl_context: ssl.SSLContext | None

    async def _request_authentication(self) -> None:
        _require_tls(self.server_capabilities)
        context = self._ssl_context
        if context is None:
            raise ConfigError("Missing MySQL TLS context")
        # aiomysql 0.3 duplicates the socket during the TLS upgrade. Windows
        # Proactor cannot register that socket twice. Send Protocol::SSLRequest
        # and upgrade the existing stream before handing authentication back.
        self.client_flag |= CLIENT.SSL | CLIENT.MULTI_RESULTS
        charset_id = charset_by_name(self.charset).id
        self.write_packet(struct.pack("<IIB23x", self.client_flag, MAX_PACKET_LEN, charset_id))
        await self._writer.start_tls(
            context, server_hostname=self._host, ssl_handshake_timeout=self.connect_timeout
        )
        self._secure = True
        self._ssl_context = None  # The underlying stream is already encrypted.
        try:
            await super()._request_authentication()
        finally:
            self._ssl_context = context


def tls_creator(config: Any, context: ssl.SSLContext) -> Callable[[], Awaitable[Any]]:
    """Bind credentials and TLS to this engine's pool only."""
    options = {
        "host": config.host,
        "port": config.port,
        "user": config.user,
        "password": config.password,
        "db": config.database,
        "charset": "utf8mb4",
        "client_flag": CLIENT.FOUND_ROWS,
        "connect_timeout": float(getattr(config, "connect_timeout", 10.0)),
        "init_command": "SET time_zone='+00:00'",
        "ssl": context,
    }

    async def connect() -> Any:
        connection = _AsyncTLSConnection(**options)
        try:
            await connection._connect()
        except BaseException:
            connection.close()
            raise
        return connection

    return connect
