classdef Data < handle
    % PYFEFI2.DATA Wrapper for pyfefi2.Data
    %
    % Constructor usage:
    %   data = pyfefi2.Data(config_source)
    %   data = pyfefi2.Data(config_source, 'slices', '1:100, :, :')
    %   data = pyfefi2.Data(config_source, 'max_memory', 2e9, 'use_cache', false)
    %
    % Slices syntax (MATLAB 1-based indexing, 'end' keyword supported):
    %   ':'          -> all indices along that axis
    %   'n'          -> single index n (collapses dimension)
    %   'end'        -> last element (collapses dimension)
    %   'end-N'      -> N before last (collapses dimension)
    %   'a:b'        -> range a to b inclusive
    %   'a:end'      -> range a to last inclusive
    %   'a:end-N'    -> range a to N before last
    %   'a:s:b'      -> range a to b with step s
    %   'a:s:end'    -> stepped range to end
    %   Comma-separated, exactly 3 components, e.g. '20:50, :, end'

    properties
        PythonData
        Config % Holds the pyfefi2.Config wrapper
    end

    properties (Dependent)
        x, y, z
    end

    methods
        function obj = Data(config_source, varargin)
            % DATA Constructor
            % config_source: path string or pyfefi2.Config object

            obj.ensureLoaded();

            % Handle Config Input
            if isa(config_source, 'pyfefi2.Config')
                obj.Config = config_source;
                py_cfg = obj.Config.PythonConfig;
            elseif isa(config_source, 'py.pyfefi2.config.Config')
                % Wrap it
                obj.Config = pyfefi2.Config(config_source);
                py_cfg = config_source;
            elseif ischar(config_source) || isstring(config_source)
                % Create new config
                obj.Config = pyfefi2.Config(config_source);
                py_cfg = obj.Config.PythonConfig;
            else
                error('Invalid config input. Must be path or pyfefi2.Config.');
            end

            % Parse optional name-value arguments
            p = inputParser;
            addParameter(p, 'slices', '');
            addParameter(p, 'max_memory', 0);
            addParameter(p, 'use_cache', true);
            addParameter(p, 'save_cache', false);
            addParameter(p, 'max_open', 1);
            parse(p, varargin{:});

            % Build Python kwargs struct
            s = struct();
            s.max_memory = double(p.Results.max_memory);
            s.use_cache = logical(p.Results.use_cache);
            s.save_cache = logical(p.Results.save_cache);
            s.max_open = int32(p.Results.max_open);

            if ~isempty(p.Results.slices)
                s.slices = pyfefi2.Data.parseSlices(p.Results.slices);
            end

            obj.PythonData = py.pyfefi2.Data(py_cfg, py.kwargs(s));
        end

        function delete(obj)
            if ~isempty(obj.PythonData)
                obj.PythonData = [];
            end
            if ~isempty(obj.Config)
                obj.Config = [];
            end
        end

        function val = get(obj, frame, name)
            % GET Access data: data.get(frame, 'Ni')
            args = py.tuple({int32(frame), name});
            getitem = py.getattr(obj.PythonData, '__getitem__');
            py_val = getitem(args);
            val = double(py_val);
            clear py_val getitem args;
        end

        function val = time(obj, frame)
            py_val = obj.PythonData.time(frame);
            val = double(py_val);
            clear py_val;
        end

        function val = interpolate(obj, points, frame, name)
            py_points = obj.to_py(points);
            py_val = obj.PythonData.interpolate(py_points, frame, name);
            val = double(py_val);
            clear py_val py_points;
        end

        function varargout = subsref(obj, s)
            % SUBSREF Allow data(frame, 'name') syntax
            if strcmp(s(1).type, '()') && numel(s(1).subs) == 2
                val = obj.get(s(1).subs{1}, s(1).subs{2});
                if numel(s) > 1
                    if nargout == 0
                        builtin('subsref', val, s(2:end));
                    else
                        [varargout{1:nargout}] = builtin('subsref', val, s(2:end));
                    end
                else
                    varargout{1} = val;
                end
            else
                if nargout == 0
                    builtin('subsref', obj, s);
                else
                    [varargout{1:nargout}] = builtin('subsref', obj, s);
                end
            end
        end

        % Coordinate Getters
        function v = get.x(obj)
            % 【修改】拆分获取和转换步骤，显式清除避免泄漏
            py_x = py.getattr(obj.PythonData, 'x');
            v = double(py_x);
            clear py_x;
        end

        function v = get.y(obj)
            py_y = py.getattr(obj.PythonData, 'y');
            v = double(py_y);
            clear py_y;
        end

        function v = get.z(obj)
            py_z = py.getattr(obj.PythonData, 'z');
            v = double(py_z);
            clear py_z;
        end

        % Cache management
        function clear_cache(obj)
            obj.PythonData.clear();
        end
    end

    methods (Access = private)
        function py_obj = to_py(~, data)
            try
                py_obj = py.numpy.array(data);
            catch
                if isvector(data)
                    py_obj = py.list(num2cell(data));
                else
                    error('Data conversion to Python failed: ensure numpy is accessible or simplify data shape.');
                end
            end
        end
    end

    methods (Static)
        function ensureLoaded()
            % Ensures the underlying python library and functions are loaded
            if isempty(which('py.pyfefi2.Data'))
                try
                    py.importlib.import_module('pyfefi2');
                    py.importlib.import_module('pyfefi2.fns.norm');
                    py.importlib.import_module('pyfefi2.fns.pressure');
                catch ME
                    error('Python pyfefi2 module could not be loaded: %s', ME.message);
                end
            end
        end

        function py_tuple = parseSlices(slice_str)
            % PARSESLICES Parse a MATLAB-style slicing string into a
            % Python tuple of slice/int objects.
            %
            % Uses MATLAB's 1-based indexing convention.  Each integer
            % component is shifted by -1 to become 0-based for Python.
            %
            % Syntax: "a, b, c" | "[a, b, c]" | "{a, b, c}"
            %   a, b, c may be ':', 'n', 'a:b', or 'a:s:b'
            %
            % Returns: py.tuple with exactly 3 elements

            s = stripSlicesOuter(slice_str);

            parts = strsplit(s, ',');
            if numel(parts) ~= 3
                error('pyfefi2:Data:InvalidSlices', ...
                    'Slices string must contain exactly 3 comma-separated components, got %d: "%s"', ...
                    numel(parts), slice_str);
            end

            py_parts = cell(1, 3);
            for i = 1:3
                py_parts{i} = pyfefi2.Data.parseSingleSlice(strtrim(parts{i}));
            end

            py_tuple = py.tuple(py_parts);
        end

        function py_obj = parseSingleSlice(comp)
            % PARSESINGLESLICE Parse one slice component string.
            %
            % Supports MATLAB 1-based indexing with 'end' keyword.
            %
            % Valid forms:
            %   ':'          -> py.slice(None, None, None)
            %   'n'          -> int32(n-1)                (1-based -> 0-based)
            %   'end'        -> int32(-1)                 (last element)
            %   'end-N'      -> int32(-(N+1))             (N from end)
            %   'a:b'        -> py.slice(a-1, b)
            %   'a:end'      -> py.slice(a-1, None)       (to end)
            %   'a:end-N'    -> py.slice(a-1, -(N+1))     (to N from end)
            %   'a:s:b'      -> py.slice(a-1, b, s)
            %   'a:s:end'    -> py.slice(a-1, None, s)
            %   'a:s:end-N'  -> py.slice(a-1, -(N+1), s)

            comp = strtrim(comp);

            if strcmp(comp, ':')
                py_obj = py.slice(py.None, py.None, py.None);
                return;
            end

            if contains(comp, ':')
                parts = strsplit(comp, ':');

                if numel(parts) < 2 || numel(parts) > 3
                    error('pyfefi2:Data:InvalidSlice', ...
                        'Invalid slice syntax: "%s". Use '':''  or ''n'' or ''a:b'' or ''a:s:b''.', comp);
                end

                if numel(parts) == 2
                    a_val = pyfefi2.Data.resolveEndToken(parts{1}, 'start');
                    b_val = pyfefi2.Data.resolveEndToken(parts{2}, 'stop');
                    py_obj = py.slice(a_val, b_val, py.None);
                else
                    a_val = pyfefi2.Data.resolveEndToken(parts{1}, 'start');
                    s_val = pyfefi2.Data.resolveEndToken(parts{2}, 'step');
                    b_val = pyfefi2.Data.resolveEndToken(parts{3}, 'stop');
                    py_obj = py.slice(a_val, b_val, s_val);
                end
            else
                py_obj = pyfefi2.Data.resolveEndToken(comp, 'scalar');
            end
        end

        function py_val = resolveEndToken(tok, context)
            % RESOLVEENDTOKEN Resolve a slice token that may contain 'end'.
            %
            % context: 'scalar', 'start', 'stop', or 'step'
            %
            %   'end' as stop    -> py.None (Python "to end")
            %   'end' as other   -> int32(-1) (Python last-element index)
            %   'end-N' as stop  -> int32(-N)
            %   'end-N' as other -> int32(-(N+1))
            %
            % Ordinary numbers are converted from 1-based to 0-based
            % in all contexts except 'step'.

            tok = strtrim(tok);

            if startsWith(tok, 'end')
                if strcmp(context, 'step')
                    error('pyfefi2:Data:InvalidSlice', ...
                        '"end" keyword is not supported in the step position: "%s".', tok);
                end

                if strcmp(tok, 'end')
                    if strcmp(context, 'stop')
                        py_val = py.None;
                    else
                        py_val = int32(-1);
                    end
                    return;
                end

                N = str2double(extractAfter(tok, 'end-'));
                if isnan(N) || N ~= round(N)
                    error('pyfefi2:Data:InvalidSlice', ...
                        'Invalid "end" expression: "%s". Expected "end" or "end-N" with integer N.', tok);
                end
                N = int32(N);

                if strcmp(context, 'stop')
                    py_val = int32(-N);
                else
                    py_val = int32(-(N + 1));
                end
                return;
            end

            % Plain number
            n = str2double(tok);
            if isnan(n)
                error('pyfefi2:Data:InvalidSlice', ...
                    'Unrecognized slice token: "%s".', tok);
            end

            if strcmp(context, 'step')
                py_val = int32(n);
            else
                py_val = int32(n - 1);
            end
        end
    end
end

function s = stripSlicesOuter(s)
    % Strip optional outer brackets ([ ], { }) and whitespace
    s = strtrim(s);
    if isempty(s), return; end
    switch s(1)
        case {'[', '{'}
            s = s(2:end);
        otherwise
            return;
    end
    if isempty(s), return; end
    switch s(end)
        case {']', '}'}
            s = s(1:end-1);
    end
    s = strtrim(s);
end
