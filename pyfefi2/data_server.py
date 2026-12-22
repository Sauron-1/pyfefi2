import base64
import grp
import json
import logging
import mimetypes
import os
import time
import weakref
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
from aiohttp import web
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import compress
from .dataset import NcDataset, SZ3Dataset

log = logging.getLogger(__name__)


def relative_path(text):
    """Parse a decoded route tail. The empty tail denotes the served root."""
    if not text:
        return PurePosixPath()
    text.encode('utf-8')  # Never accept surrogate escapes for raw filesystem bytes.
    if '\x00' in text or '\\' in text or any(
        part in ('', '.', '..') for part in text.removesuffix('/').split('/')
    ):
        raise ValueError("Invalid server path")
    return PurePosixPath(text)


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate configuration field {key!r}")
        obj[key] = value
    return obj


def _fields(record, allowed):
    if not isinstance(record, dict) or record.keys() - allowed:
        raise ValueError(f"Expected an object with fields from {sorted(allowed)}")


def _name(value):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError("Expected a nonempty string")
    value.encode('utf-8')
    return value


def _strings(record, field):
    values = record.get(field, [])
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list")
    return [_name(value) for value in values]


def _rules(record, field):
    return {relative_path(path.removeprefix('/')) for path in _strings(record, field)}


@lru_cache(maxsize=1)
def parse_config(contents):
    """Validate the entire file before accepting any grants. Cache by exact contents."""
    config = json.loads(contents, object_pairs_hook=_unique_fields)
    _fields(config, {'users', 'groups'})
    groups = config.get('groups', {})
    if not isinstance(groups, dict) or not isinstance(config.get('users'), list):
        raise ValueError("Expected a groups object and a users list")
    configured = {}
    rule_fields = {'whitelist', 'blacklist'}
    for name, group in groups.items():
        _fields(group, rule_fields)
        configured[_name(name)] = _rules(group, 'whitelist'), _rules(group, 'blacklist')

    users = {}
    seen = set()
    for user in config['users']:
        _fields(user, rule_fields | {'name', 'key', 'keys', 'groups'})
        name = _name(user.get('name'))
        allow = _rules(user, 'whitelist')
        deny = _rules(user, 'blacklist')
        linux = set()
        for group in _strings(user, 'groups'):
            if group in configured:
                group_allow, group_deny = configured[group]
                allow.update(group_allow)
                deny.update(group_deny)
            else:
                linux.add(group)
        rules = frozenset(allow), frozenset(deny), frozenset(linux)

        keys = _strings(user, 'keys')
        if 'key' in user:
            keys.append(_name(user['key']))
        if not keys:
            raise ValueError(f"Missing public key for {name!r}")
        for key in keys:
            raw = base64.b64decode(key, validate=True)
            if (name, raw) in seen:
                raise ValueError(f"Duplicate public key for {name!r}")
            seen.add((name, raw))
            public_key = Ed25519PublicKey.from_public_bytes(raw)
            users.setdefault(name, []).append((public_key, rules))
    return users


def fd_path(fd):
    return f'/proc/self/fd/{fd}'


@contextmanager
def _open_at(parent, name):
    # Follow links normally and keep the selected file open through the read.
    fd = os.open(name, os.O_PATH, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


class Permissions:
    def __init__(self, root, whitelist, blacklist, groups):
        self.root = root
        self.base = os.readlink(fd_path(root)) if blacklist else None
        self.whitelist = whitelist
        self.blacklist = blacklist
        self.gids = set()
        for group in groups:
            try:
                self.gids.add(grp.getgrnam(group).gr_gid)
            except (KeyError, OSError):
                log.warning("Ignoring unknown or unavailable group %r", group)

    def _linux_access(self, fd, *, read=False, search=False):
        """Use group permissions for a matching group, otherwise use other."""
        if not self.gids:
            return False
        info = os.fstat(fd)
        group = info.st_gid in self.gids
        can_read = info.st_mode & (0o040 if group else 0o004)
        can_search = info.st_mode & (0o010 if group else 0o001)
        return (not read or bool(can_read)) and (not search or bool(can_search))

    def _blocked(self, path):
        return any(path.is_relative_to(rule) for rule in self.blacklist)

    def _allowed(self, path, fd, searchable, *, directory=None):
        if self._blocked(path):
            return False
        if self.blacklist:
            # An alias must not bypass a blacklist on a target in the served tree.
            target = PurePosixPath(os.readlink(fd_path(fd)))
            if target.is_relative_to(self.base) and self._blocked(target.relative_to(self.base)):
                return False

        is_dir = os.path.isdir(fd)
        if directory is not None and directory != is_dir:
            return False
        if not is_dir and not os.path.isfile(fd):
            return False
        for rule in self.whitelist:
            if path.is_relative_to(rule):
                return True
            if is_dir and rule.is_relative_to(path) and not self._blocked(rule):
                return True  # Navigate to an allowed descendant. Check each child separately.
        return searchable and self._linux_access(fd, read=True, search=is_dir)

    @contextmanager
    def target(self, path, *, directory=False, dataset=False):
        if self._blocked(path) or not (self.whitelist or self.gids):
            raise PermissionError
        with ExitStack() as files:
            fd = self.root
            searchable = bool(self.gids)
            for index, name in enumerate(path.parts, 1):
                searchable = searchable and self._linux_access(fd, search=True)
                if dataset and index == len(path.parts):
                    # Only absence of the preferred format permits a fallback.
                    try:
                        fd = files.enter_context(_open_at(fd, name + '.sz3'))
                        path = path.with_name(name + '.sz3')
                        break
                    except FileNotFoundError:
                        name += '.nc'
                        path = path.with_name(name)
                fd = files.enter_context(_open_at(fd, name))

            if not self._allowed(path, fd, searchable, directory=directory):
                raise PermissionError
            yield fd, path, searchable

    def listdir(self, path):
        visible = []
        with self.target(path, directory=True) as (fd, _, searchable):
            searchable = searchable and self._linux_access(fd, search=True)
            for name in os.listdir(fd_path(fd)):
                try:
                    child = path / relative_path(name)
                    with _open_at(fd, name) as item:
                        if self._allowed(child, item, searchable):
                            visible.append(name)
                except (OSError, ValueError):
                    # Skip broken links and entries that disappeared during the listing.
                    continue
        return visible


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
        self.root = os.open(self.base, os.O_PATH | os.O_DIRECTORY)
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
        for key, rules in users.get(user_id, ()):
            try:
                key.verify(signature, message)
            except InvalidSignature:
                continue
            return Permissions(self.root, *rules)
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
                response = web.json_response({'files': permissions.listdir(path)})
            else:
                with permissions.target(path, dataset=query != 'raw') as (fd, actual, _):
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
