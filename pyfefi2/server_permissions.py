"""Read-only authorization for the Linux data server."""

import base64
import errno
import grp
import json
import logging
import os
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

import posix1e as acl
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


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


@dataclass(frozen=True)
class Policy:
    whitelist: frozenset
    blacklist: frozenset
    linux_groups: frozenset

    def resolve(self):
        """Only the names assigned to this authenticated identity can confer access."""
        gids = set()
        for name in self.linux_groups:
            try:
                gids.add(grp.getgrnam(name).gr_gid)
            except KeyError:
                log.warning("Ignoring unknown group %r", name)
            except OSError:
                log.exception("Cannot resolve group %r", name)
        return Permissions(self.whitelist, self.blacklist, gids)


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
        policy = Policy(frozenset(allow), frozenset(deny), frozenset(linux))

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
            users.setdefault(name, []).append((public_key, policy))
    return users


def fd_path(fd):
    return f'/proc/self/fd/{fd}'


def _group_access(fd, info, gids, required):
    """Evaluate group entries only. With an extended ACL the group bits are its mask."""
    try:
        entries = acl.ACL(file=fd_path(fd))
    except OSError as exc:
        if exc.errno == errno.ENOTSUP:
            group_bits = (info.st_mode >> 3) & 0o7
            return info.st_gid in gids and group_bits & required == required
        log.warning("Cannot read access ACL: %s", exc)
        return False

    if not entries.valid():
        return False
    allowed = False
    for entry in entries:
        if entry.tag_type == acl.ACL_MASK:
            if not _includes(entry.permset, required):
                return False
        elif (
            (entry.tag_type == acl.ACL_GROUP_OBJ and info.st_gid in gids)
            or (entry.tag_type == acl.ACL_GROUP and entry.qualifier in gids)
        ):
            allowed |= _includes(entry.permset, required)
    return allowed


def _includes(permissions, required):
    bits = (os.R_OK if permissions.read else 0) | (os.X_OK if permissions.execute else 0)
    return bits & required == required


@contextmanager
def _child(parent, name):
    # A single component at a time, relative to an already pinned directory.
    # O_PATH also lets us reject devices and FIFOs without opening them for I/O.
    if name in ('', '.', '..') or '/' in name:
        raise PermissionError
    fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@dataclass
class Permissions:
    whitelist: frozenset
    blacklist: frozenset
    gids: set

    def blocked(self, path):
        return any(path.is_relative_to(rule) for rule in self.blacklist)

    def _allowed(self, path, fd, searchable, *, directory=None):
        """The same decision applies to a direct request and a listed child."""
        if self.blocked(path):
            return False
        info = os.fstat(fd)
        is_dir = stat.S_ISDIR(info.st_mode)
        if directory is not None and directory != is_dir:
            return False
        if not is_dir and not stat.S_ISREG(info.st_mode):
            return False
        for rule in self.whitelist:
            if path.is_relative_to(rule):
                return True
            if is_dir and rule.is_relative_to(path) and not self.blocked(rule):
                return True  # Navigation only. Each child gets its own decision.
        required = os.R_OK | os.X_OK if is_dir else os.R_OK
        return searchable and _group_access(fd, info, self.gids, required)

    def _searchable(self, fd):
        return _group_access(fd, os.fstat(fd), self.gids, os.X_OK)

    @contextmanager
    def target(self, root, path, *, directory=False, dataset=False):
        """Yield the authorized descriptor, actual relative path and Linux search state."""
        if self.blocked(path) or not (self.whitelist or self.gids):
            raise PermissionError
        with ExitStack() as stack:
            fd = root
            searchable = bool(self.gids)
            for part in path.parts[:-1]:
                searchable = searchable and self._searchable(fd)
                fd = stack.enter_context(_child(fd, part))
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise PermissionError

            if path.parts:
                searchable = searchable and self._searchable(fd)
                if dataset:
                    # Preserve SZ3 preference. Only absence permits falling back to NC.
                    try:
                        fd = stack.enter_context(_child(fd, path.name + '.sz3'))
                        path = path.with_name(path.name + '.sz3')
                    except FileNotFoundError:
                        path = path.with_name(path.name + '.nc')
                        fd = stack.enter_context(_child(fd, path.name))
                else:
                    fd = stack.enter_context(_child(fd, path.name))

            if not self._allowed(path, fd, searchable, directory=directory):
                raise PermissionError
            yield fd, path, searchable

    def listdir(self, root, path):
        visible = []
        with self.target(root, path, directory=True) as (fd, _, searchable):
            searchable = searchable and self._searchable(fd)
            for name in os.listdir(fd_path(fd)):
                try:
                    child = path / relative_path(name)
                    with _child(fd, name) as item:
                        if self._allowed(child, item, searchable):
                            visible.append(name)
                except (OSError, ValueError):
                    # An entry may disappear or become inaccessible during enumeration.
                    continue
        return visible
