import grpc

def load_ssl_credentials(cert_file, key_file, ca_cert=None):
    with open(cert_file, 'rb') as f:
        cert = f.read()
    with open(key_file, 'rb') as f:
        key = f.read()
    if ca_cert:
        with open(ca_cert, 'rb') as f:
            ca = f.read()
        credentials = grpc.ssl_server_credentials(
            [(key, cert)],
            root_certificates=ca,
            require_client_auth=True
        )
    else:
        credentials = grpc.ssl_server_credentials([(key, cert)])
    return credentials

def create_client_channel(address, cert_file=None, key_file=None, ca_cert=None):
    if ca_cert:
        with open(ca_cert, 'rb') as f:
            ca_bytes = f.read()
        if cert_file and key_file:
            with open(cert_file, 'rb') as f:
                cert_bytes = f.read()
            with open(key_file, 'rb') as f:
                key_bytes = f.read()
            creds = grpc.ssl_channel_credentials(
                root_certificates=ca_bytes,
                private_key=key_bytes,
                certificate_chain=cert_bytes
            )
        else:
            creds = grpc.ssl_channel_credentials(root_certificates=ca_bytes)
    else:
        creds = grpc.ssl_channel_credentials()
    return grpc.aio.secure_channel(address, creds)
