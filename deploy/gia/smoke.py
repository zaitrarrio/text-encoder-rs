"""Host-side executable or image test, no network beyond loopback and no GPU."""
import argparse
import http.client
import json
import os
import secrets
import socket
import struct
import subprocess
import time
from pathlib import Path

WAN = 'umt5-xxl/wan@v1'
OTHER = 't5-v1.1-xxl/default@v1'


def exercise(port, token):
    def call(path, payload=None, expected=200, authenticated=True):
        client = http.client.HTTPConnection('127.0.0.1', port, timeout=4)
        headers = {'Content-Type': 'application/json'}
        if authenticated:
            headers['Authorization'] = f'Bearer {token}'
        try:
            if payload is None:
                client.request('GET', path)
            else:
                client.request('POST', path, json.dumps(payload, ensure_ascii=False).encode(), headers)
            response = client.getresponse()
            body = response.read()
            assert response.status == expected, (path, response.status)
            return response.headers, body
        finally:
            client.close()

    for attempt in range(80):
        try:
            assert json.loads(call('/ping')[1])['status'] == 'ok'
            break
        except (OSError, http.client.HTTPException):
            if attempt == 79:
                raise
            time.sleep(.1)
    assert json.loads(call('/health')[1])['backend'] == 'mock'
    payload = {'prompt': 'A música atravessa o oceano. 夜', 'encoder_id': WAN, 'tenant': 'a'}
    path = '/v1/' + WAN + '/encode'
    call(path, payload, expected=401, authenticated=False)
    call(path, {**payload, 'encoder_id': OTHER}, expected=400)
    info = json.loads(call('/v1/' + WAN + '/checkin', {'client': 'smoke'})[1])
    assert (info['encoder_id'], info['dim'], info['max_tokens']) == (WAN, 4096, 512)
    h, data = call(path, payload)
    magic, version, dtype, n, dim = struct.unpack('>4sBBII', data[:14])
    assert (magic, version, dtype, dim) == (b'EMB1', 1, 1, 4096)
    assert 0 < n <= 512 and len(data) == 14 + n * dim * 2
    assert int(h['X-Tokens']) == n and int(h['X-Dim']) == dim
    h2, data2 = call('/v1/encode', payload)
    assert h2['X-Cache'] == 'hit' and data2 == data
    h3, _ = call(path, {**payload, 'tenant': 'b'})
    assert h3['X-Cache'] == 'miss' and h3['X-Embedding-Key'] != h['X-Embedding-Key']
    h4, _ = call('/v1/encode', {**payload, 'encoder_id': OTHER})
    assert h4['X-Embedding-Key'] != h['X-Embedding-Key']
    call(path, {**payload, 'prompt': 'x' * 65537}, expected=400)
    print(f'PASS mock HTTP, auth, Wan/T5 isolation, cache isolation, EMB1 BF16 [{n},{dim}], input bound')


def main():
    parser = argparse.ArgumentParser()
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--binary', type=Path)
    selection.add_argument('--image')
    args = parser.parse_args()
    env = {'BACKEND':'mock', 'AUTH_TOKEN':secrets.token_hex(24), 'MOCK_LATENCY_MS':'0'}
    if args.binary:
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        server = subprocess.Popen([str(args.binary.resolve())],
                                  env={**os.environ, **env, 'PORT':str(port)})
        try:
            exercise(port, env['AUTH_TOKEN'])
        finally:
            server.terminate()
            server.wait(5)
    else:
        cmd = ['docker','run','--pull=never','--read-only','--tmpfs','/tmp:rw,nosuid,nodev,noexec',
               '--cap-drop=ALL','-d','-p','127.0.0.1::8790']
        for key in env:
            cmd.extend(['-e',key])
        cid = subprocess.check_output(cmd+[args.image], text=True, env={**os.environ, **env}).strip()
        try:
            port = subprocess.check_output(['docker','port',cid,'8790/tcp'],text=True).strip()
            exercise(int(port.rsplit(':',1)[1]), env['AUTH_TOKEN'])
            subprocess.run(['docker','image','inspect',args.image,'--format','size {{.Size}} bytes'],check=True)
        finally:
            subprocess.run(['docker','rm','-f',cid],check=True)


if __name__ == '__main__':
    main()
