import asyncio, ssl, msgpack, struct, logging

logger = logging.getLogger("iriath.network")


class RPCError(Exception):
    """The RPC reached the master and a handler failed (the master sent back
    {"error": ...}). The transport itself is fine - callers must NOT treat
    this as a lost connection: reconnecting/re-registering can't fix a
    server-side handler error, and doing so in a loop is exactly the
    re-registration storm this class exists to prevent (see FIX_NOTES.md,
    session 5)."""


class SecureServer:
    def __init__(self, host, port, certfile, keyfile, cafile=None):
        self.host = host
        self.port = port
        self.ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        self.ssl_context.load_cert_chain(certfile, keyfile)
        if cafile:
            self.ssl_context.load_verify_locations(cafile)
            self.ssl_context.verify_mode = ssl.CERT_REQUIRED
        self.handlers = {}

    def register_handler(self, method, func):
        self.handlers[method] = func

    async def start(self):
        server = await asyncio.start_server(self._handle_client, self.host, self.port, ssl=self.ssl_context)
        logging.info(f"Secure server listening on {self.host}:{self.port}")
        async with server:
            await server.serve_forever()

    async def _handle_client(self, reader, writer):
        try:
            while True:
                length_bytes = await reader.readexactly(4)
                length = struct.unpack("!I", length_bytes)[0]
                payload = await reader.readexactly(length)
                request = msgpack.unpackb(payload)
                method = request.get("method")
                if method in self.handlers:
                    try:
                        response = await self.handlers[method](request.get("params"))
                        data = msgpack.packb({"result": response})
                    except Exception as e:
                        logging.exception(f"handler for {method!r} raised an exception")
                        data = msgpack.packb({"error": f"{type(e).__name__}: {e}"})
                else:
                    data = msgpack.packb({"error": "unknown method"})
                writer.write(struct.pack("!I", len(data)) + data)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, ssl.SSLError, OSError):
            # Peer went away mid-exchange (worker killed, network drop, TLS
            # teardown race). Routine on this network - not worth a traceback.
            pass
        finally:
            # wait_closed() can itself raise ConnectionResetError if the peer
            # slammed the socket shut - previously that escaped as an
            # "Unhandled exception in client_connected_cb" ERROR line in the
            # master log for every abrupt disconnect.
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionResetError, ssl.SSLError, OSError):
                pass

class SecureClient:
    def __init__(self, host, port, cafile=None, verify=True):
        self.host = host
        self.port = port
        if verify and cafile:
            self.ssl_context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
            self.ssl_context.load_verify_locations(cafile)
            self.ssl_context.check_hostname = False
        else:
            self.ssl_context = ssl.create_default_context()
            self.ssl_context.check_hostname = False
            self.ssl_context.verify_mode = ssl.CERT_NONE

    async def call(self, method, params, timeout=None):
        """One RPC round-trip on a fresh TLS connection. `timeout` (seconds)
        caps the WHOLE exchange including connect+handshake - without it a
        call to a wedged-but-listening master awaits forever, during which
        the worker sends no heartbeats and gets reaped as stale. Size it to
        the payload: heartbeats deserve a short one, a multi-hundred-MB
        shard transfer a generous one. None = no cap (old behavior)."""
        if timeout is not None:
            # wait_for, not asyncio.timeout: the repo floor is Python 3.10.
            return await asyncio.wait_for(self._call(method, params), timeout)
        return await self._call(method, params)

    async def _call(self, method, params):
        reader, writer = await asyncio.open_connection(self.host, self.port, ssl=self.ssl_context)
        try:
            request = msgpack.packb({"method": method, "params": params})
            writer.write(struct.pack("!I", len(request)) + request)
            await writer.drain()
            length_bytes = await reader.readexactly(4)
            length = struct.unpack("!I", length_bytes)[0]
            response = msgpack.unpackb(await reader.readexactly(length))
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except (ConnectionResetError, ssl.SSLError, OSError):
                pass
        if "error" in response:
            # Application-level failure, NOT a transport failure - see
            # RPCError's docstring for why the distinction matters.
            raise RPCError(f"{method}: {response['error']}")
        return response["result"]
