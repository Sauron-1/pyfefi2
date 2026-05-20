# pyfefi2 MATLAB API Reference

## Overview

The `pyfefi2` MATLAB package (located in `MATLAB/+pyfefi2/`) provides a thin wrapper around the Python/C++ `pyfefi2` library for post-processing simulation data from the `fefi`/`gcPIC` global simulation code. It bridges to the Python stack via MATLAB's built-in `py.*` interface.

**Five classes** are exposed in the `pyfefi2` package:

| Class | Purpose |
|---|---|
| `pyfefi2.Config` | Reads simulation configuration from `fefi.input` |
| `pyfefi2.Data` | Loads and caches 3D field data from NetCDF/SZ3 files |
| `pyfefi2.InterpData` | Interpolates field data at arbitrary (`x`,`y`,`z`) coordinates |
| `pyfefi2.Units` | Physical unit conversions and derived quantities |
| `pyfefi2.LineTracer` | Field-line / streamline tracing via compiled C++ kernels |

**Prerequisite**: The Python `pyfefi2` package must be importable by the Python interpreter that MATLAB uses. The first call to any MATLAB wrapper triggers `py.importlib.import_module('pyfefi2')` along with the `pyfefi2.fns.norm` and `pyfefi2.fns.pressure` submodules.

---

## 1. `pyfefi2.Config`

Reads and holds the simulation configuration. Wraps the Python `pyfefi2.Config` class, which in turn wraps a Fortran namelist file (`fefi.input`) via `f90nml`.

### 1.1 Constructor

```
cfg = pyfefi2.Config(path)
cfg = pyfefi2.Config(py_config_object)
cfg = pyfefi2.Config(path, 'diag_idx', 0, 'data_type', 'float32', 'cache_folder', '/tmp/cache', 'Re', 6371e3)
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `path` | `char` or `string` | *(required)* | Path to the simulation data folder containing `fefi.input` |
| `py_config_object` | `py.pyfefi2.config.Config` | — | Wrap an existing Python Config object (no extra key/value pairs) |
| `diag_idx` | integer | 0 | Diagnostic index used to select field file prefix: 0=auto-detect, 1=`fieldds`, 2=`fieldns`, 3=`fieldmp`, 4=`fieldeq` |
| `data_type` | `'float32'` or `'float64'` | `'float32'` | Floating-point precision for coordinate arrays |
| `cache_folder` | `char` or `string` | `[]` (auto) | Folder for coordinate/lookup caches; if unset, reads `PYFEFI_CACHE_FOLDER` env var |
| `Re` | scalar double | auto-detect | Earth radius in meters; auto-detected as `2440e3` (Mercury) or `6371e3` (Earth) based on file prefix |

Any additional key/value pairs passed to the MATLAB constructor (`varargin{:}`) are forwarded to the Python `py.pyfefi2.Config(...)` constructor.

### 1.2 Properties

| Property | Type | Description |
|---|---|---|
| `cfg.grid_size` | `[1×3] double` | Simulation grid dimensions `[nx, ny, nz]` |
| `cfg.path` | `char` | Absolute path to the simulation data folder |

### 1.3 Methods

#### `get(key, default_val)`

```
val = cfg.get(key)
val = cfg.get(key, default_val)
```

Retrieves a value from the Fortran namelist dictionary. The `key` argument is a namelist group name or parameter path.

| Argument | Type | Default | Description |
|---|---|---|---|
| `key` | `char` or `string` | *(required)* | Namelist key, e.g. `'input_parameters'`, `'changeparameters'`, `'pyfefiparams'` |
| `default_val` | any | `py.None` | Fallback value if the key is not found |

**Return**: The raw Python object, auto-converted to native MATLAB type when simple:
- `py.str` → `char`
- `py.int` / `py.float` → `double`
- Nested dicts/lists remain as Python objects (access via further `.get()` calls or MATLAB's `dict(...)`)

**Usage patterns**:
```matlab
% Get a group dictionary
input_params = cfg.get('input_parameters');
% Access nested values (returns Python object; use double() to convert)
simtype = input_params.get('simtype');
simtype_val = double(simtype(1));

% Get with default
custom = cfg.get('pyfefiparams', py.dict);
```

#### `get_units(scaled, Re)`

```
units = cfg.get_units()
units = cfg.get_units('scaled', true)
units = cfg.get_units('scaled', false)
units = cfg.get_units('scaled', true, 'Re', 6371e3)
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `scaled` | `logical` | `true` | If `true`, length unit `L = Re` (Earth radius); if `false`, `L = di / R_lambda` |
| `Re` | double scalar | value from Config | Override the Earth radius for unit calculation |

**Return**: `pyfefi2.Units` object (see Section 4).

---

## 2. `pyfefi2.Data`

Loads and caches 3D simulation field data. Wraps Python `pyfefi2.Data`. Data is loaded lazily from NetCDF or SZ3-compressed files and kept in an LRU (Least Recently Used) in-memory cache.

### 2.1 Constructor

```
data = pyfefi2.Data(config_source)
data = pyfefi2.Data(config_source, 'slices', '1:100, :, :')
data = pyfefi2.Data(config_source, 'max_memory', 2e9, 'use_cache', false)
data = pyfefi2.Data(config_source, 'slices', ':, :, 1', 'max_open', 4)
```

All optional arguments are passed as **name-value pairs** (compatible with MATLAB's `inputParser`). The `slices` parameter is a string using MATLAB's **1-based indexing** convention (see §2.2).

#### `config_source` argument (first positional)

| Input Type | Behavior |
|---|---|
| `pyfefi2.Config` object | Uses `obj.Config` property; constructs `obj.PythonData` via `py.pyfefi2.Data(py_cfg, ...)` |
| `py.pyfefi2.config.Config` (raw Python) | Wraps it in `pyfefi2.Config`, then constructs Python Data |
| `char` or `string` path | Creates `pyfefi2.Config(path)`, then constructs Python Data |

#### Name-value pair arguments

| Parameter | Type | Default | Description |
|---|---|---|---|
| `slices` | `char` or `string` | `''` (full grid) | MATLAB-style slice string defining which portion of the grid to load. See §2.2 for full details. |
| `max_memory` | double scalar | `0` (auto) | Maximum memory in **bytes** for caching field arrays. If ≤ 0, uses `min(system_memory / 3, 2e10)`. |
| `use_cache` | `logical` | `true` | Whether to cache loaded array data in memory |
| `save_cache` | `logical` | `false` | Whether to save cache to disk (requires `cache_folder` in Config) |
| `max_open` | integer | `1` | Maximum number of simultaneously open NetCDF/SZ3 files |

### 2.2 The `slices` Argument in Detail

The `slices` argument is a **string** in MATLAB's 1-based indexing notation that controls which subset of the full 3D simulation grid is loaded into memory. It specifies selectors for the three curvilinear coordinates `(p, q, w)`. Internally, `parseSlices` converts the string to a `py.tuple` with the appropriate 0-based integer or `py.slice` objects, and `parseSingleSlice` handles the 1→0 index shift.

#### Slice component syntax

Each of the 3 comma-separated components follows MATLAB convention. The `end` keyword is fully supported for expressing positions relative to the grid boundary.

| Component string | MATLAB meaning | Python object | Notes |
|---|---|---|---|
| `':'` | All elements | `py.slice(None, None, None)` | No index shift needed |
| `'n'` | Select index **n** (1-based), collapses dimension | `int(n - 1)` | e.g. `'20'` → Python `int(19)` |
| `'end'` | Last element (1-based), collapses dimension | `int(-1)` | Resolved by Python `convert()` to `n-1` |
| `'end-N'` | **N** before last, collapses dimension | `int(-(N+1))` | e.g. `'end-2'` → `int(-3)` → resolved to `n-3` |
| `'a:b'` | Range **a** through **b** inclusive | `py.slice(a-1, b)` | e.g. `'1:100'` → `slice(0, 100)` |
| `'a:end'` | Range **a** through last element | `py.slice(a-1, py.None)` | `None` → resolved to `n` by `convert()` |
| `'a:end-N'` | Range **a** through **N** before last | `py.slice(a-1, -(N+1))` | e.g. `'1:end-1'` → `slice(0, -1)` → resolved to `slice(0, n-1)` |
| `'a:s:b'` | Range with step | `py.slice(a-1, b, s)` | Step is unchanged (unitless) |
| `'a:s:end'` | Range with step to end | `py.slice(a-1, py.None, s)` | |
| `'a:s:end-N'` | Range with step to N before end | `py.slice(a-1, -(N+1), s)` | |

**The `end` keyword is not supported in the step position** (e.g., `'1:end:10'`) and raises an error.

Optional outer brackets are stripped silently. All of these are equivalent:
```
'20, :, :'
'[20, :, :]'
'{20, :, :}'
```

#### Why `end` mapping uses Python negatives instead of grid_size

When the MATLAB parser encounters `end` or `end-N`, it maps directly to Python negative integers (e.g. `end` → `int(-1)`, `end-2` → `int(-3)`) or `None` (for `end` as a range stop). The Python `Coordinates.convert()` method then resolves these negatives to positive grid-relative values using the per-dimension grid size. This design means the MATLAB parser **never needs access to `grid_size`** — the library handles the resolution internally.

#### Conversion reference

| MATLAB input (1-based) | Meaning | Python object | After `convert()` (n=100) |
|---|---|---|---|
| `1:100` | Indices 1, 2, …, 100 | `slice(0, 100)` | `slice(0, 100)` |
| `20` | Single index 20 | `int(19)` | `int(19)` |
| `'end'` | Single last element | `int(-1)` | `int(99)` |
| `'end-3'` | Third from last | `int(-4)` | `int(96)` |
| `'1:end'` | All elements | `slice(0, None)` | `slice(0, 100)` |
| `'1:end-1'` | All but last | `slice(0, -1)` | `slice(0, 99)` |
| `'1:2:end'` | Every other to end | `slice(0, None, 2)` | `slice(0, 100, 2)` |
| `'1:2:end-3'` | Every other, stop 3 from end | `slice(0, -4, 2)` | `slice(0, 96, 2)` |
| `'end:-1:1'` | Reverse all elements | `slice(-1, 0, -1)` | `slice(99, 0, -1)` |

#### What each element type does to the output dimensionality

| `slices` string | Result shape per variable | Dimensionality |
|---|---|---|
| `':, :, :'` (or empty `''`) | `[nx, ny, nz]` | 3D |
| `'20, :, :'` | `[ny, nz]` | 2D |
| `'20, 10, :'` | `[nz]` | 1D |
| `':, :, 1'` | `[nx, ny]` | 2D |
| `'end, :, :'` | `[ny, nz]` | 2D (last p-slice) |
| `'end-1, :, :'` | `[ny, nz]` | 2D (second-to-last p-slice) |
| `'1:50, :, :'` | `[50, ny, nz]` | 3D |
| `'1:end-10, :, :'` | `[nx-10, ny, nz]` | 3D |

#### Internal processing pipeline

```
Input: '20, 1:end, :'
  1. stripSlicesOuter            → '20, 1:end, :'
  2. strsplit(',')               → {'20', '1:end', ':'}
  3. resolveEndToken('20', 'scalar')  → int32(19)
     resolveEndToken('1', 'start')    → int32(0)
     resolveEndToken('end', 'stop')   → py.None
     → py.slice(int32(0), py.None, py.None)
  4. py.tuple(...)               → py.tuple({int32(19), slice(0, None), slice(None, None, None)})
  5. Passed to Python Data via py.kwargs(s) with key 'slices'
  6. Python: Coordinates.convert() resolves None→n as stop, clamps bounds
  7. Python: SlcTranspose transposes from NetCDF order to MATLAB order
```

#### Examples

```matlab
% Load the full 3D simulation volume (no slices argument)
data_full = pyfefi2.Data(cfg);

% Same, explicit
data_full = pyfefi2.Data(cfg, 'slices', ':, :, :');

% Load only the last p-slice
data_lastp = pyfefi2.Data(cfg, 'slices', 'end, :, :');

% Load the first grid layer in w (MATLAB 1-based)
data_eq = pyfefi2.Data(cfg, 'slices', ':, :, 1');

% Load a sub-volume: p = 10..99, all q, all w
data_sub = pyfefi2.Data(cfg, 'slices', '10:100, :, :');

% All but the last 5 elements along p
data_trim = pyfefi2.Data(cfg, 'slices', '1:end-5, :, :');

% Every other grid point from 1 to end
data_half = pyfefi2.Data(cfg, 'slices', '1:2:end, :, :');

% Center 10 elements around the middle along w
half_nz = cfg.grid_size(3);
data_mid = pyfefi2.Data(cfg, 'slices', ':, :, end/2-5:end/2+5');

% Reverse along p: from end down to 1
data_rev = pyfefi2.Data(cfg, 'slices', 'end:-1:1, :, :');

% Brackets are optional and equivalent
data_a = pyfefi2.Data(cfg, 'slices', '[20:50, :, :]');
data_b = pyfefi2.Data(cfg, 'slices', '{20:50, :, :}');
data_c = pyfefi2.Data(cfg, 'slices', '20:50, :, :');
```

#### Error conditions

The parser validates input strictly:
- Must contain exactly **3 comma-separated components** (error otherwise)
- Single-index components must be integers, `end`, or `end-N` (unrecognized → error)
- `end-N` must have an integer `N` (non-integer → error)
- `end` in the **step** position (e.g., `'1:end:10'`) → error
- Range bounds must be numeric or `end` (non-numeric / unrecognized → error)

#### Memory considerations

The `max_memory` parameter determines the cache budget. If the requested slice is too large:
- A 3D full-grid array may require `nx × ny × nz × 4 bytes` (for float32)
- The cache can hold `max_arrays = max_memory / array_size - 3` arrays (minimum 3)
- If `max_arrays < 3`, a `ValueError` is raised
- For 2D or 1D slices (with one or two dimensions collapsed), the per-array memory is proportionally smaller

### 2.3 Properties

| Property | Type | Description |
|---|---|---|
| `data.x` | double array | Cartesian x-coordinate grid (same shape as loaded slices) |
| `data.y` | double array | Cartesian y-coordinate grid |
| `data.z` | double array | Cartesian z-coordinate grid |
| `data.Config` | `pyfefi2.Config` | The Config object used to construct this Data instance |

The coordinate arrays are computed lazily on first access via `meshgrid(p, q, w, indexing='ij')` and `coordinates.to_cartesian()`. They are cached after first computation.

### 2.4 Data Access Methods

#### `get(frame, name)` — explicit method call

```
arr = data.get(frame, name)
```

| Argument | Type | Description |
|---|---|---|
| `frame` | integer scalar | Frame number (simulation time step index) |
| `name` | `char` or `string` | Variable name or registered function name |

**Return**: `double` array of shape matching the slices specification.

#### `data(frame, name)` — overloaded `()` operator

Identical to `data.get(frame, name)` via MATLAB's `subsref` overload. Convenient syntax:

```matlab
Bx = data(400, 'Bx');
Ni = data(400, 'Ni');
Bn = data(400, 'B_norm');
```

### 2.5 Valid `name` Values for Data Access

#### NetCDF variables (from simulation output files)

Any variable name stored in the NetCDF/SZ3 dataset files. Common names include:
- Vector components: `Bx`, `By`, `Bz`, `Ex`, `Ey`, `Ez`, `Jx`, `Jy`, `Jz`, `Upx`, `Upy`, `Upz`
- Scalar fields: `Ni`, `Ti1par`, `Ti1per`, `kB`, `mi`, `e`, `mu0`

> **Vector auto-combination**: If `name` is not found but `name + 'x'` is found (e.g., `'B'` when `'Bx'`, `'By'`, `'Bz'` exist), the three components are loaded and stacked into a 4D array where the last dimension is the component index (size 3). Example: `data(400, 'B')` returns `[nx, ny, nz, 3]`.

#### Registered derived functions

These are computed on-the-fly from base variables (listed in `pyfefi2/fns/norm.py` and `pyfefi2/fns/pressure.py`):

| `name` | Formula | Required NetCDF variables |
|---|---|---|
| `B_norm` | √(Bx² + By² + Bz²) | `Bx`, `By`, `Bz` |
| `Up_norm` | √(Upx² + Upy² + Upz²) | `Upx`, `Upy`, `Upz` |
| `J_norm` | √(Jx² + Jy² + Jz²) | `Jx`, `Jy`, `Jz` |
| `E_norm` | √(Ex² + Ey² + Ez²) | `Ex`, `Ey`, `Ez` |
| `Ti1` | (1/3)(Ti1par + 2·Ti1per) | `Ti1par`, `Ti1per` |
| `Pth` | (1/3)·kB·Ni·(Ti1par + 2·Ti1per) | `kB`, `Ni`, `Ti1par`, `Ti1per` |
| `Pd` | 0.5·mi·Ni·(Upx² + Upy² + Upz²) | `Ni`, `Upx`, `Upy`, `Upz`, `mi` |
| `Pb` | 0.5/μ₀·(Bx² + By² + Bz²) | `Bx`, `By`, `Bz`, `mu0` |

#### Coordinate and constant names

| `name` | Return Value |
|---|---|
| `'x'`, `'y'`, `'z'` | The respective coordinate arrays |
| `'mi'`, `'kB'`, `'e'`, `'mu0'` | `1` (these are constants, with the actual values available via `Units`) |

---

## 3. `pyfefi2.InterpData`

Interpolates simulation field data onto arbitrary (`x`, `y`, `z`) coordinates (in Cartesian space). Wraps Python `pyfefi2.InterpData`. Uses the compiled C++ B-spline interpolation kernels (order 1–4, default 2) via `pyfefi_kernel.interp`.

### 3.1 Constructor

```
idata = pyfefi2.InterpData(data_source, xs, ys, zs)
idata = pyfefi2.InterpData(data_source, xs, ys, zs, 'max_memory', 1e9, 'order', 2)
```

### 3.2 The `xs`, `ys`, `zs` Arguments — Mixed Scalar/Vector Behavior

This is a key design feature. Each of `xs`, `ys`, `zs` can independently be either a **scalar** or a **vector** (1D array). The MATLAB wrapper uses a private static method `to_py()` to handle each coordinate argument:

```matlab
function val = to_py(v)
    if isscalar(v)
        val = v;              % Pass MATLAB scalar → Python float
    else
        val = py.numpy.array(v);  % Pass MATLAB vector → NumPy array
    end
end
```

This is critical because passing a scalar through `py.numpy.array()` would create a **0-dimensional NumPy array**, which causes `TypeError: len() of unsized object` in the Python code. The `to_py()` helper prevents this by keeping scalars as raw Python floats.

#### Dimension combinations and resulting InterpData behavior

The combination of scalar vs. vector choices for `(xs, ys, zs)` determines the shape of the interpolated output:

| `xs` type | `ys` type | `zs` type | Output shape for `idata(frame, name)` | Use case |
|---|---|---|---|---|
| vector | scalar | scalar | `[len(xs)]` — 1D line along x | Field profile along x-axis at fixed (y,z) |
| scalar | vector | scalar | `[len(ys)]` — 1D line along y | Field profile along y-axis at fixed (x,z) |
| scalar | scalar | vector | `[len(zs)]` — 1D line along z | Field profile along z-axis at fixed (x,y) |
| vector | vector | scalar | `[len(xs), len(ys)]` — 2D plane | Field in xy-plane at fixed z |
| vector | scalar | vector | `[len(xs), len(zs)]` — 2D plane | Field in xz-plane at fixed y |
| scalar | vector | vector | `[len(ys), len(zs)]` — 2D plane | Field in yz-plane at fixed x |
| vector | vector | vector | `[len(xs), len(ys), len(zs)]` — 3D volume | Full 3D interpolated field |

#### How it works internally

1. **Coordinate slicing**: The Python `InterpData.__init__` constructs `self.slices` as:
   ```python
   self.slices = tuple(0 if np.isscalar(c) else slice(None) for c in [xs, ys, zs])
   ```
   — scalar coordinates produce index `0` (collapsed dimension), vector coordinates produce `slice(None)` (kept dimension).

2. **Meshgrid computation** (in `_init_coords`):
   ```python
   x, y, z = np.meshgrid(self.xs, self.ys, self.zs, indexing='ij')
   self.x = x.copy('F')[self.slices]  # squeeze out collapsed dims
   self.y = y.copy('F')[self.slices]
   self.z = z.copy('F')[self.slices]
   ```
   The `[self.slices]` indexing squeezes out any dimension where a scalar was given. The result is a Fortran-contiguous array of exactly the remaining dimensions.

3. **Data loading**: If constructed with a `Config` (instead of an existing `Data`), the `InterpData` automatically determines the minimal source data slice via `config.minimum_slice()`, creates an internal `Data` object, and caches it.

4. **Interpolation**: The `pqw` (curvilinear) coordinates of the target points are computed via `coordinates.from_cartesian()`. B-spline interpolation of the given `order` is then performed from the source grid `(p_data, q_data, w_data)` to the target grid `(p_target, q_target, w_target)`.

#### Examples

```matlab
cfg = pyfefi2.Config('/path/to/sim');

% 1D line: Bx along x-axis at y=0, z=0
idata_line = pyfefi2.InterpData(cfg, linspace(-10, 10, 100), 0, 0);
Bx_profile = idata_line(400, 'Bx');  % → [100×1] double

% 2D plane: Ni in the xy-plane at z=5
idata_plane = pyfefi2.InterpData(cfg, linspace(-10, 10, 50), linspace(-10, 10, 40), 5);
Ni_plane = idata_plane(400, 'Ni');  % → [50×40] double

% 3D volume: B_norm in a sub-volume
idata_vol = pyfefi2.InterpData(cfg, linspace(-5, 5, 20), linspace(-5, 5, 20), linspace(-5, 5, 15));
Bn_vol = idata_vol(400, 'B_norm');  % → [20×20×15] double

% Mixed: field line-like path (irregular, not a grid)
% InterpData with single scalar for all dims → single point
idata_pt = pyfefi2.InterpData(cfg, 3.14, -2.71, 0.5);
Bx_val = idata_pt(400, 'Bx');  % → scalar double

% Pass additional Python args: interpolation order and max_memory
idata = pyfefi2.InterpData(cfg, linspace(-10, 10, 100), 0, 0, 'order', 3, 'max_memory', 2e9);
```

### 3.3 Data Source Argument

| Input Type | Behavior |
|---|---|
| `pyfefi2.Data` object | Uses its existing `Data` and `Config`; interpolation is relative to the already-loaded slices |
| `pyfefi2.Config` object | Creates an internal `Data` with a slice auto-calculated to cover the interpolation points |
| `char` or `string` path | Creates `Config(path)` then proceeds as above |
| Raw Python object | Passed directly to Python `py.pyfefi2.InterpData` |

### 3.4 Optional Arguments (after xs, ys, zs)

These are forwarded as MATLAB `varargin{:}` to the Python constructor:

| Argument | Type | Default | Description |
|---|---|---|---|
| `max_memory` | double scalar | Config-based auto | Max cache memory in bytes |
| `order` | integer 1–4 | `2` | B-spline interpolation order |

### 3.5 Properties

| Property | Type | Description |
|---|---|---|
| `idata.x` | double array | Cartesian x-coordinates at interpolation points (squeezed shape) |
| `idata.y` | double array | Cartesian y-coordinates |
| `idata.z` | double array | Cartesian z-coordinates |

### 3.6 Data Access Methods

Identical to `Data`:

```
arr = idata.get(frame, name)
arr = idata(frame, name)    % via overloaded ()
```

Same valid `name` values as `Data` (§2.5), including registered functions. The returned data is double-precision, regardless of the underlying storage type.

---

## 4. `pyfefi2.Units`

Provides physical unit conversions derived from simulation parameters (solar wind conditions, magnetic field strength) and `scipy.constants`. Wraps Python `pyfefi2.units.Units`.

### 4.1 Constructor

```
units = pyfefi2.Units()
units = pyfefi2.Units(py_units_object)
units = pyfefi2.Units(scaled)                 % MATLAB bool passed to Python
units = pyfefi2.Units(scaled, Re)             % if scalars, passes to Python ctor
```

| Case | Description |
|---|---|
| No arguments | Constructs Python `Units()` with defaults |
| Single argument, is a Python Units object | Wraps it directly (`obj.PythonUnits = varargin{1}`) |
| Otherwise | Passes all `varargin` to Python `py.pyfefi2.units.Units(...)` constructor |

The Python constructor signature is: `Units(nml, scaled=True, Re=6371e3)` where `nml` is the f90nml config dict and `scaled` controls whether lengths are scaled to Earth radius.

> **Typically obtained via `cfg.get_units()`** rather than constructed directly.

### 4.2 Unit Access Methods

Three equivalent access syntaxes are supported:

```
% Dot notation (like a struct)
val = units.B_norm;
val = units.Bx;
val = units.m;

% Parenthesized notation (like a dict/containers.Map)
val = units('N');
val = units('Ti1par');

% Explicit method call
val = units.get('B');
```

The `subsref` overload for `.` first tries to find a MATLAB class method/property; if that fails, it falls back to Python unit lookup.

### 4.3 Complete List of Unit Names

#### Basic physical units

| Name | Meaning | Formula |
|---|---|---|
| `kB` | Boltzmann constant | `scipy.constants.k` |
| `mu0` | Vacuum permeability | `scipy.constants.mu_0` |
| `m` | Proton mass | `scipy.constants.m_p` |
| `B` | Magnetic field unit | `‖B_sw‖ × 1e-9` T |
| `N` | Number density unit | `N_sw × 1e6` m⁻³ |
| `L` | Length unit | `Re` (scaled) or `di / R_lambda` (unscaled) |
| `t` | Time unit | `scale_factor / ω_i` (scaled) or `1 / ω_i` (unscaled) |

#### Derived physical units (computed from basic units)

| Name | Formula |
|---|---|
| `v` | `L / t` |
| `E` | `v × B` |
| `q` | `m / (t × B)` |
| `J` | `q × v × N` |
| `T` | `m × v² / kB` |

#### Aliases

| Alias | Equivalent to |
|---|---|
| `R` | `L` |
| `V` | `v` |
| `Up` | `v` |
| `Ni` | `N` |
| `mi` | `m` |
| `e` | `q` |

#### Axis-specific component aliases

For each of `{B, E, J, Up}`:
- `Bx`, `By`, `Bz` → same value as `B`
- `Ex`, `Ey`, `Ez` → same value as `E`
- `Jx`, `Jy`, `Jz` → same value as `J`
- `Upx`, `Upy`, `Upz` → same value as `Up`

These axis-specific entries allow dimensional analysis to work correctly (e.g., `Bx` and `By` have the same physical dimension as `B`).

#### Temperature aliases

| Name | Equivalent to |
|---|---|
| `Ti1` | `T` |
| `Ti1par` | `T` |
| `Ti1per` | `T` |

#### Registered derived function values (as units)

These are the unit-scale values of the same functions that `Data` computes element-wise:

| Name | Formula |
|---|---|
| `B_norm` | `‖(Bx, By, Bz)‖` at unit scale |
| `Up_norm` | `‖(Upx, Upy, Upz)‖` at unit scale |
| `J_norm` | `‖(Jx, Jy, Jz)‖` at unit scale |
| `E_norm` | `‖(Ex, Ey, Ez)‖` at unit scale |
| `Ti1` | `(1/3)(Ti1par + 2·Ti1per)` at unit scale |
| `Pth` | `(1/3)·kB·Ni·(Ti1par + 2·Ti1per)` at unit scale |
| `Pd` | `0.5·mi·Ni·(Upx² + Upy² + Upz²)` at unit scale |
| `Pb` | `(0.5/μ₀)·(Bx² + By² + Bz²)` at unit scale |

#### Solar wind parameters

| Name | Meaning |
|---|---|
| `Re` | Earth radius (m) |
| `Neq` | Equatorial density from `bnvt_eq[3]` |
| `Nsw` | Solar wind number density (m⁻³) |
| `Tsw` | Solar wind temperature (K) |
| `Vsw` | Solar wind velocity vector `[Vx, Vy, Vz]` (m/s) |
| `Ma` | Alfvén Mach number = `−‖Vsw‖ / Va × 1e3` |
| `Bsw` | Solar wind B-field vector `[Bx, By, Bz] × 1e-9` T |
| `Va` | Alfvén velocity = `B₀ / √(μ₀·N₀·m_p)` (m/s) |

### 4.4 Usage Pattern

```matlab
cfg = pyfefi2.Config('/path/to/sim');
u = cfg.get_units();  % scaled units

% Convert code units to SI
B0_T = u.B;           % Magnetic field unit in Tesla
L0_m = u.L;           % Length unit in meters
t0_s = u.t;           % Time unit in seconds
Ni0_m3 = u.N;         % Density unit in m^-3

% Multiply code-normalized data by unit to get SI
% e.g., B [code] * u.B [T] → B [T]
%       Ni [code] * u.Ni [m^-3] → Ni [m^-3]
```

---

## 5. `pyfefi2.LineTracer`

Performs field-line (streamline) tracing using compiled C++ kernels. Wraps Python `pyfefi2.line_tracer.LineTracer2` (2D) or `LineTracer3` (3D). The C++ implementation uses:
- B-spline interpolation of order 2 for evaluating the vector field at sub-grid positions
- Adaptive 4th-order Runge-Kutta integration with step-size control
- Bidirectional tracing (forward and backward from the seed point)
- OpenMP parallelism for batch tracing (`trace_many`, `find_open_close`)

### 5.1 Constructor

#### 2D Tracing

```
tracer = pyfefi2.LineTracer(vx, vy)
tracer = pyfefi2.LineTracer(vx, vy, 'delta', [dx, dy], 'start', [x0, y0])
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `vx` | 2D numeric matrix | *(required)* | x-component of the vector field |
| `vy` | 2D numeric matrix | *(required)* | y-component of the vector field |
| `delta` | `[1×2]` numeric | `[1, 1]` | Grid spacing `[dx, dy]` in physical units |
| `start` | `[1×2]` numeric | `[0, 0]` | Physical coordinate of the grid origin `(x0, y0)` |

#### 3D Tracing

```
tracer = pyfefi2.LineTracer(vx, vy, vz)
tracer = pyfefi2.LineTracer(vx, vy, vz, 'delta', [dx, dy, dz], 'start', [x0, y0, z0])
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `vx` | 3D numeric matrix | *(required)* | x-component of the vector field |
| `vy` | 3D numeric matrix | *(required)* | y-component of the vector field |
| `vz` | 3D numeric matrix | *(required)* | z-component of the vector field |
| `delta` | `[1×3]` numeric | `[1, 1, 1]` | Grid spacing `[dx, dy, dz]` |
| `start` | `[1×3]` numeric | `[0, 0, 0]` | Physical coordinate of the grid origin `(x0, y0, z0)` |

#### Dimension detection heuristic

The constructor auto-detects 2D vs. 3D based on the third positional argument:
- If `nargin ≥ 3` and `varargin{3}` is numeric **and** has the same number of elements/shape as `vx` → treated as `vz` (3D case)
- Otherwise → 2D case

All field arrays (`vx`, `vy`, `vz`) are internally cast to **`single`** (float32) before being wrapped as NumPy arrays, because the C++ kernels operate exclusively on `float` (not `double`).

#### Coordinate system

The conversion between the vector field's **index space** and **physical space** is:
```
index = (physical_coord - start) / delta
physical_coord = index * delta + start
```

- `delta` is the physical distance between adjacent grid points
- `start` is the physical coordinate of the first grid point
- The tracing operates in **physical space** but evaluates the field via B-spline interpolation in **index space**

#### Properties

| Property | Type | Description |
|---|---|---|
| `tracer.dim` | integer (2 or 3) | Traced dimension (read-only, set at construction) |

### 5.2 `trace(init, ...)` — Trace a Single Field Line

```
line = tracer.trace(init)
line = tracer.trace(init, 'step_size', 0.05, 'max_iter', 10000, 'term_val', 1e-3)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `init` | `[1×dim]` numeric | *(required)* | Seed point in physical coordinates |

**Name-Value tracing parameters**:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `step_size` | scalar double | `0.01` | Initial integration step size (physical units) |
| `tol` | scalar double | `1e-6` | Absolute error tolerance for adaptive step control |
| `tol_rel` | scalar double | `1e-6` | Relative error tolerance for adaptive step control |
| `max_step` | scalar double | `1.0` | Maximum allowed integration step |
| `min_step` | scalar double | `1e-4` | Minimum allowed integration step |
| `max_iter` | integer | `5000` | Maximum number of integration steps (halts if exceeded) |
| `min_dist` | scalar double | `0.0` | Minimum distance to seed point for termination (0 = disabled) |
| `term_val` | scalar double | `1e-2` | Field magnitude threshold — tracing stops when `‖field‖ ≤ term_val` |

**Return**: `N×2` (2D) or `N×3` (3D) double matrix of points along the field line.

The tracing is **bidirectional**: it first traces in the **negative** direction from the seed, then in the **positive** direction. The two halves are concatenated (negative reversed) so that point 1 is the most negative end and point N is the most positive end. If the line is a closed loop where the negative and positive ends meet, the seed appears only once.

**Termination conditions** (any one stops the trace):
1. `‖field(pos)‖ ≤ term_val` — field magnitude too small
2. Position goes out of the grid bounds (defined as `[2, shape-3]` in index space; the buffer accounts for the B-spline interpolation order of 2)
3. `max_iter` iterations reached
4. Position contains NaN

### 5.3 `trace_many(inits, ...)` — Trace Multiple Field Lines in Parallel

```
lines = tracer.trace_many(inits)
lines = tracer.trace_many(inits, 'step_size', 0.05, 'max_iter', 20000)
```

| Parameter | Type | Description |
|---|---|---|
| `inits` | `M×2` or `M×3` matrix | Seed points, one per row |

**Name-Value parameters**: Same as `trace()` (§5.2).

**Return**: `1×M` MATLAB cell array. Each cell `lines{i}` contains an `Ni×dim` double matrix.

The tracing is parallelized via **OpenMP** (`schedule(guided)`). Each iteration in the parallel loop calls `bidir_trace` for one seed point independently.

### 5.4 `find_roots(inits, ...)` — Endpoint Analysis for Topology

```
roots = tracer.find_roots(inits)
roots = tracer.find_roots(inits, 'term_val', 1e-3)
```

| Parameter | Type | Description |
|---|---|---|
| `inits` | `M×2` or `M×3` matrix | Seed points |

**Name-Value parameters**: Same standard tracing parameters (§5.2). Note: `report_num` is explicitly excluded from this call (it would cause a `TypeError`).

**Return**: `M×4×Dim` double array.

For each seed point `i`, the `4×Dim` slice contains:

| Row index | Content |
|---|---|
| `roots(i, 1, :)` | Last point of the negative-direction trace (the "negative end") |
| `roots(i, 2, :)` | Second-to-last point of the negative-direction trace |
| `roots(i, 3, :)` | Second-to-last point of the positive-direction trace |
| `roots(i, 4, :)` | Last point of the positive-direction trace (the "positive end") |

If a trace direction terminates immediately (0 steps), the corresponding entries are **zero-filled** (structurally present but zero-valued).

**Use case**: This is designed for field-line topology analysis — by examining the endpoints, one can classify whether a field line connects to different boundary regions (open) or returns to itself (closed).

**Parallelism**: OpenMP `schedule(dynamic)`.

### 5.5 `find_open_close(ends_flags, trace_flags, ...)` — Grid-Based Topology Classification

```
result = tracer.find_open_close(ends_flags, trace_flags)
result = tracer.find_open_close(ends_flags, trace_flags, 'report_num', 1000, 'step_size', 0.05)
```

| Parameter | Type | Description |
|---|---|---|
| `ends_flags` | `uint8` array, shape = field shape | Flag array marking **termination/boundary regions**. Cells with non-zero value act as termination zones — tracing stops when a field line enters such a cell. The 8-bit value of the flag is recorded. |
| `trace_flags` | `uint8` array, shape = field shape | Flag array marking **cells to trace**. Cells with value `0` are skipped entirely. Non-zero cells are candidates for tracing. |
| `report_num` | integer, default `0` | Progress reporting frequency. If `0`, defaults to `total_points` (report once). Otherwise, reports every `report_num` iterations. |

**Name-Value tracing parameters**: Same standard set (§5.2), plus `report_num`.

**Return**: `uint16` array of the same shape as the field arrays.

**Return value encoding**: Each cell's `uint16` value encodes the endpoint topology:
```
result = (flag_at_negative_end << 8) | flag_at_positive_end
```
where `flag_at_negative_end` is the `ends_flags` value at the cell where the negative-direction trace terminated, and `flag_at_positive_end` is from the positive direction.

If a cell's line is invalid (line length < 2, or both ends out of bounds), the cell is left as the **initial sentinel value** (`0xFFFF`, i.e., `uint16(65535)`).

**Algorithm**:
1. Only **interior cells** (index ≥ 2 from each boundary) are considered; a 2-cell buffer from all edges is excluded
2. Cells are shuffled randomly before processing (to even out workload)
3. For each candidate cell, a seed is placed at the cell center: `seed = index × delta + start`
4. A bidirectional trace is performed from the seed
5. The first/last in-bound points are identified (skipping out-of-bound portions)
6. The `ends_flags` values at both ends are read and combined into the result
7. All cells along the traced line are filled with the same result flag via `TraceGrid`

**Parallelism**: OpenMP `schedule(dynamic)` with thread-local accounting. Progress is reported per segment of `report_num`.

### 5.6 Internal Type Conversion of Tracing Parameters

All tracing parameters are type-cast before being passed to the C++ Python bindings:

| Parameter | Cast to |
|---|---|
| `step_size`, `tol`, `tol_rel`, `max_step`, `min_step`, `min_dist`, `term_val` | `single` (float32) |
| `max_iter` | `int32` |
| `report_num` | `uint32` |

These are assembled into a Python `py.kwargs(s)` struct where `s` is a MATLAB struct with the appropriately typed fields.

---

## 6. Internal Details

### 6.1 Module Loading

All classes except `LineTracer` rely on `pyfefi2.Data.ensureLoaded()` which imports:
```matlab
py.importlib.import_module('pyfefi2');
py.importlib.import_module('pyfefi2.fns.norm');
py.importlib.import_module('pyfefi2.fns.pressure');
```

`LineTracer` does its own import of `pyfefi2.line_tracer` (with a fallback to `pyfefi2.pyfefi_kernel.tracer`).

These are called once (idempotent due to the `which('py.pyfefi2.Data')` check) and ensure all Python modules and registered functions are available.

### 6.2 Type Conversions at the MATLAB–Python Boundary

| Direction | MATLAB type | Python/NumPy type |
|---|---|---|
| MATLAB → Python (Data) | `int32(frame)` | Python `int` |
| MATLAB → Python (LineTracer) | `single(array)` | `py.numpy.array` of `float32` |
| MATLAB → Python (LineTracer flags) | `uint8(array)` | `py.numpy.array` of `uint8` |
| MATLAB → Python (InterpData coords) | scalar double (via `to_py`) | Python `float` |
| MATLAB → Python (InterpData coords) | vector double (via `to_py`) | `py.numpy.array` of `float64` |
| Python → MATLAB (Data/InterpData) | NumPy array | `double(...)` |
| Python → MATLAB (LineTracer find_open_close) | NumPy array of `uint16` | `uint16(...)` |
| Python → MATLAB (Config.get) | `py.str` → `char`, `py.int`/`py.float` → `double` |

### 6.3 Coordinate System Overview

The underlying simulation uses a **curvilinear coordinate system** `(p, q, w)` which maps to Cartesian `(x, y, z)` via coordinate transforms implemented in C++:

- **Cartesian** (`grid_type = 1`, `coordinate = ?`): identity transform; `p→x`, `q→y`, `w→z`
- **CartesianMod** (`coordinate = -13`): Non-uniform Cartesian with configurable stretching
- **SphereMod** (`coordinate = 16`): Spherical modified coordinates for global magnetosphere simulations

The `Data.x`, `Data.y`, `Data.z` properties and the `InterpData.xs/ys/zs` interpolation coordinates are always in **Cartesian space**. The curvilinear-to-Cartesian conversion is handled automatically by the library.

---

## 7. Complete Working Example

```matlab
% =====================================================
% Full workflow: load data, get units, interpolate, trace
% =====================================================

% 1. Load configuration
cfg = pyfefi2.Config('/data/simulations/run001');
fprintf('Grid size: [%d, %d, %d]\n', cfg.grid_size);
fprintf('Data path: %s\n', cfg.path);

% 2. Open the full dataset
data = pyfefi2.Data(cfg);
% Or with a slice: data = pyfefi2.Data(cfg, 'slices', ':, :, 1');  % first w-plane

% 3. Get physical units
units = cfg.get_units();
fprintf('B unit: %.2e T\n', units.B);
fprintf('N unit: %.2e m^-3\n', units.N);
fprintf('L unit: %.2e m\n', units.L);

% 4. Read field data at frame 400
frame = 400;
Bx = data(frame, 'Bx');   % 3D array of Bx component
By = data(frame, 'By');
Bz = data(frame, 'Bz');
Ni = data(frame, 'Ni');
B_mag = data(frame, 'B_norm');   % registered derived function

% 5. Interpolate along the x-axis at y=0, z=0
idata = pyfefi2.InterpData(cfg, linspace(-15, 15, 200), 0, 0);
Ni_profile = idata(frame, 'Ni');  % 200-element vector

% 6. Interpolate a 2D equatorial plane
xs = linspace(-20, 20, 100);
ys = linspace(-20, 20, 100);
idata_plane = pyfefi2.InterpData(cfg, xs, ys, 0);
Bz_plane = idata_plane(frame, 'Bz');  % [100×100] matrix

% 7. Trace magnetic field lines
% Grid spacing and origin (example: uniform Cartesian grid)
dx = (cfg.get('input_parameters').get('domain').get(2) - ...
      cfg.get('input_parameters').get('domain').get(1)) / cfg.grid_size(1);
dy = (cfg.get('input_parameters').get('domain').get(4) - ...
      cfg.get('input_parameters').get('domain').get(3)) / cfg.grid_size(2);
dz = (cfg.get('input_parameters').get('domain').get(6) - ...
      cfg.get('input_parameters').get('domain').get(5)) / cfg.grid_size(3);

tracer = pyfefi2.LineTracer(Bx, By, Bz, ...
    'delta', [dx, dy, dz], ...
    'start', [x0, y0, z0]);   % x0/y0/z0 from domain limits

% Trace a single line
seed = [5.0, 0.0, 0.0];
line = tracer.trace(seed, 'step_size', 0.05, 'max_iter', 10000);
% line is Nx3: [x_points, y_points, z_points]

% Trace many lines in parallel
n_seeds = 50;
seeds = [linspace(-8, 8, n_seeds)', zeros(n_seeds, 1), zeros(n_seeds, 1)];
lines = tracer.trace_many(seeds);

% Plot first few lines
figure; hold on;
for i = 1:min(5, n_seeds)
    l = lines{i};
    plot3(l(:,1), l(:,2), l(:,3));
end
xlabel('x'); ylabel('y'); zlabel('z');
title('Field lines');
```
