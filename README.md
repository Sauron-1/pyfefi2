# PyFefi2
Post processor for Prof. Wang's fefi code, mainly used for global simulations. This lib is meant to work with curvilinear netCDF outputs, especially the pnetcdf version.

## Building
A C++20 compatible compiler with OpenMP is required. The library also requires [pybind11](https://github.com/pybind/pybind11) and [xsimd](https://github.com/xtensor-stack/xsimd) to build. You can manually install the libraries so that cmake can find them, or clone the Git repos into "thirdparty" folder, or let cmake to download them from GitHub.

## Usage

### Basic usage

Here is a simple example code:

```python
import numpy as np
import matplotlib.pyplot as plt

from pyfefi2 import Data, Config, Slice, InterpData

path = '/path/to/fefi.input'
cfg = Config(path)
units = cfg.get_units()
frame = 400

def example1():
    # If you'd like (Nx, 1, Nz) arrays, use Slice[:, [cfg.grid_size[1]//2], :].
    slc = Slice[:, cfg.grid_size[1]//2, :]

    data = Data(cfg, slices=slc)

    # The read data will be cached in memory.
    # Default maximun cache size is 1/3 of the system RAM.
    Ni = data[frame, 'Ni'] * units.N

    plt.figure()
    plt.pcolormesh(data.x, data.z, Ni)
    plt.gca().set_aspect(1)
    plt.title('Example 1')
    plt.xlabel('$x$ ($R_E$)')
    plt.ylabel('$z$ ($R_E$)')

def example2():
    xs = np.linspace(5, 20, 101)
    zs = np.linspace(-10, 10, 101)

    data = InterpData(cfg, xs, 0, zs)
    # Or, if you want to reuse raw data cache,
    # data_raw = Data(cfg, slices=cfg.minimum_slice(*np.meshgrid(xs, 0, zs), extra=2))
    # data = InterpData(data_raw, xs, 0, zs)

    # Interpolated data will also be cached, and the cache size
    # is calculated independently.
    Ni = data[frame, 'Ni'] * units.N

    plt.figure()
    plt.pcolormesh(data.x, data.z, Ni)
    plt.gca().set_aspect(1)
    plt.title('Example 2')
    plt.xlabel('$x$ ($R_E$)')
    plt.ylabel('$z$ ($R_E$)')

if __name__ == '__main__':
    example1()
    example2()
    plt.show()
```

### Remote Data Access
PyFefi2 allows you to directly process simulation data hosted on a remote server without downloading the raw files manually. You'll need a credential to access a remote server. Run this command in your Python interpreter to generate the credential:
```python
>>> from pyfefi2 import Auth
>>> auth = Auth() # load or generate credential
>>> auth.print()  # print username and public key
```

You'll need to provide your username and public key to the maintainer of the remote dataset. To use the remote dataset, simply do:
```python
>>> from pyfefi2 import Config
>>> cfg = Config('https://your-domain.com/path/to/data/')
```

Data accessed via this method is compressed with the [SZ3](https://github.com/szcompressor/SZ3) lossy compression library. The default error is `1e-3`, which should be sufficiently accurate for most use cases.

### Data server permissions

The server requires Linux with /proc/self/fd available. Install the server
dependencies with `python -m pip install '.[server]'` from the checkout.
Clients do not need the server dependencies.

Pass a trusted JSON file to `start_server` as `key_path` or set
`PYFEFI_TRUSTED_KEY_PATH`. Keep it outside the served tree and writable only by
administrators. Run the server as an unprivileged account with read access to
the data it should serve. Use HTTPS and disable shared caching of signed requests.

Replace each placeholder below with the corresponding user's base64 Ed25519
public key from `Auth.print()`. In this example, `research` is a Linux group.

```json
{
  "groups": {
    "all": {"whitelist": ["/"]},
    "students": {"whitelist": ["teaching/"], "blacklist": ["teaching/answers/"]},
    "restricted": {"blacklist": ["private/"]}
  },
  "users": [
    {
      "name": "alice",
      "keys": ["ALICE_PUBLIC_KEY"],
      "groups": ["students", "research"],
      "whitelist": ["shared/notes.txt"],
      "blacklist": ["embargoed/"]
    },
    {
      "name": "bob",
      "keys": ["BOB_PUBLIC_KEY"],
      "groups": ["all", "restricted"]
    }
  ]
}
```

**Access defaults to denied.** The server combines the signed user's rules
with all assigned group rules. A matching blacklist always denies access.
Otherwise, a matching whitelist or a Linux group grant permits access.
A blacklist alone grants nothing. Bob can read everything except private/
because he has an explicit grant for the served root. Alice can read the
teaching materials and notes plus any Linux group grants. The two exclusions
apply even when research grants access.

- The administrator assigns groups in the user's `groups` array. Configured
  names take precedence over identically named Linux groups. Other names are
  looked up on the server. Unknown groups are logged and ignored. No local
  login or implicit group membership is used.
- Linux grants require at least one assigned Linux group. For each path, the
  server uses the group permissions if the owning group matches any assigned
  Linux group. Otherwise it uses the other permissions. Reading a file
  requires read permission. Listing a directory requires read and search
  permissions. Each directory along the requested path needs search permission.
  The check ignores owner permissions and ACL entries. With an
  [extended ACL](https://man7.org/linux/man-pages/man5/acl.5.html), the
  group bits can reflect the ACL mask and overstate the owning group's access.
- Paths are relative to the served root. A single leading or trailing slash
  is optional. A rule matches a file or a directory and its descendants.
  Use `/` for the whole tree. Empty paths, repeated separators, backslashes
  and dot or parent components are invalid. A whitelisted descendant permits
  filtered navigation through its ancestors. Each entry is checked separately.
- The server follows symlinks to regular files and directories, including
  targets outside the served root. Linux permissions refer to the target.
  Configured rules apply to the requested name. A blacklisted target inside
  the served tree stays blocked through a symlink. Keep links under trusted
  management and keep credentials out of all reachable directories.
- For dataset operations, authorize the actual filename including its suffix.
  The server selects .sz3 first and tries .nc only if .sz3 is absent. A
  blacklisted dataset request or selected file is denied. Raw downloads
  serve exactly the named file.

The old `mode` and `folders` fields are rejected. Each user needs a `name` and
at least one key in `keys` or `key`. Separate records for the same name must
use distinct keys. Only the record that verifies the signature applies.
Unknown fields and duplicate JSON keys are invalid. The server validates the
file at startup and checks it on every request. Replace it atomically when
editing. An unreadable or invalid update prevents access until corrected.
