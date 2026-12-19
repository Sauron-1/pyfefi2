import base64
import logging
import mimetypes
import os
import time
import weakref
from pathlib import Path

import numpy as np
from aiohttp import web
from cryptography.exceptions import InvalidSignature

from . import compress
from .dataset import NcDataset, SZ3Dataset
from .server_permissions import fd_path, parse_config, relative_path


log = logging.getLogger(__name__)


def decode_index(s):
    """Decodes a string back into a tuple of slices/integers."""
    if not s:
        return ()

    decoded = []
    for part in s.split(","):
        if ":" in part:
            # Reconstruct the slice
            # split(':') gives 1 to 3 parts
            slice_parts = [(int(p) if p != "" else None) for p in part.split(":")]
            # Ensure we have exactly 3 parts for the slice constructor
            while len(slice_parts) < 3:
                slice_parts.append(None)
            decoded.append(slice(*slice_parts))
        else:
            decoded.append(int(part))
    return tuple(decoded)


class _RawResponse(web.FileResponse):
    """Keep the authorized inode pinned until aiohttp has opened and sent it."""

    def __init__(self, fd, name):
        pinned = os.dup(fd)
        self._release = weakref.finalize(self, os.close, pinned)
        super().__init__(fd_path(pinned))
        self.content_type = mimetypes.guess_type(name)[0] or 'application/octet-stream'

    async def prepare(self, request):
        if not self._release.alive:
            return await web.StreamResponse.prepare(self, request)
        # On cancellation an executor may still be opening the path. Let the
        # finalizer release it once the worker drops its response reference.
        writer = await super().prepare(request)
        self._release()
        return writer


class Handler:
    def __init__(self, base, path='/', trusted_keys_path=None):
        self.base = Path(base)
        if trusted_keys_path is None:
            trusted_keys_path = os.environ.get('PYFEFI_TRUSTED_KEY_PATH')
        if not trusted_keys_path:
            raise ValueError("Missing trusted keys path")
        self.key_path = Path(trusted_keys_path)
        self.url_path = path.rstrip('/') + '/'

    def bind(self, app):
        app.cleanup_ctx.append(self._root)
        app.router.add_get(self.url_path + '{tail:.*}', self.send_data)

    async def _root(self, app):
        parse_config(self.key_path.read_bytes())
        self.root = os.open(self.base, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            yield
        finally:
            os.close(self.root)

    def auth(self, request):
        user_id = request.headers.get('X-Identity')
        timestamp = request.headers.get('X-Timestamp')
        signature = request.headers.get('X-Signature')
        if not all([user_id, timestamp, signature]):
            raise web.HTTPUnauthorized(text="Missing auth headers")
        try:
            if abs(time.time() - int(timestamp)) > 30:
                raise web.HTTPUnauthorized(text="Request expired")
        except (ValueError, OverflowError):
            raise web.HTTPBadRequest(text="Invalid timestamp")

        try:
            users = parse_config(self.key_path.read_bytes())
        except (OSError, ValueError, RecursionError):
            log.exception("Cannot load trusted keys and permissions")
            raise web.HTTPServiceUnavailable(text="Access configuration unavailable")

        try:
            signature = base64.b64decode(signature, validate=True)
            message = (timestamp + user_id).encode('utf-8')
        except ValueError:
            raise web.HTTPForbidden(text="Invalid signature")
        for key, policy in users.get(user_id, ()):
            try:
                key.verify(signature, message)
            except InvalidSignature:
                continue
            return policy.resolve()
        raise web.HTTPForbidden(text="Invalid signature")

    async def send_data(self, request):
        permissions = self.auth(request)
        query = request.query.get('q')
        if query not in ('list', 'raw', 'has', 'get'):
            raise web.HTTPBadRequest(text="Unknown method")
        try:
            path = relative_path(request.match_info['tail'])
        except ValueError:
            raise web.HTTPForbidden(text="Invalid path")

        try:
            if query == 'list':
                response = web.json_response({'files': permissions.listdir(self.root, path)})
            else:
                target = permissions.target(self.root, path, dataset=query != 'raw')
                with target as (fd, actual, _):
                    if query == 'raw':
                        response = _RawResponse(fd, actual.name)
                    else:
                        # Use the selected file without repeating path or format selection.
                        dataset = SZ3Dataset if actual.suffix == '.sz3' else NcDataset
                        response = self._dataset_response(request, dataset(fd_path(fd)))
        except PermissionError:
            raise web.HTTPForbidden(text="Access denied")
        except (OSError, RuntimeError):
            raise web.HTTPNotFound()
        # The same URL can produce different data for each signed identity.
        response.headers['Cache-Control'] = 'private, no-store'
        return response

    @staticmethod
    def _dataset_response(request, ds):
        name = request.query.get('name')
        if request.query['q'] == 'has':
            return web.Response(text='T' if ds.has_array(name) else 'F')
        try:
            slc = decode_index(request.query.get('slc'))
        except ValueError:
            raise web.HTTPBadRequest(text="Slice format error")
        try:
            data = ds[name, slc]
            if name == 'param' or np.isscalar(data) or data.ndim == 0:
                return web.Response(body=data.tobytes())
            return web.Response(body=compress.compress_array(data))
        except Exception:
            raise web.HTTPInternalServerError(text="Failed to read or decompress data")


def start_server(base, host, port, path='/', key_path=None):
    app = web.Application()
    hdl = Handler(base, path=path, trusted_keys_path=key_path)
    hdl.bind(app)
    web.run_app(app, host=host, port=port)
