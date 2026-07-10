import asyncio, ssl, msgpack, struct, logging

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
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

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

    async def call(self, method, params):
        reader, writer = await asyncio.open_connection(self.host, self.port, ssl=self.ssl_context)
        request = msgpack.packb({"method": method, "params": params})
        writer.write(struct.pack("!I", len(request)) + request)
        await writer.drain()
        length_bytes = await reader.readexactly(4)
        length = struct.unpack("!I", length_bytes)[0]
        response = msgpack.unpackb(await reader.readexactly(length))
        writer.close()
        await writer.wait_closed()
        if "error" in response:
            raise Exception(response["error"])
        return response["result"]
