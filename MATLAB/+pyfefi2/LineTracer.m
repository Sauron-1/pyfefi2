classdef LineTracer < handle
    % LINETRACER Wrapper for pyfefi2.line_tracer (LineTracer2 / LineTracer3)
    %
    % This class performs magnetic field line tracing (or streamline tracing)
    % using the compiled C++ kernels in pyfefi2.
    %
    % Usage:
    %   % 2D Tracing
    %   tracer = pyfefi.LineTracer(vx, vy, 'delta', [dx, dy], 'start', [x0, y0]);
    %   line = tracer.trace([0, 0], 'step_size', 0.1);
    %
    %   % 3D Tracing
    %   tracer = pyfefi.LineTracer(vx, vy, vz, 'delta', [dx, dy, dz], 'start', [x0, y0, z0]);
    %   lines = tracer.trace_many(seed_points);

    properties (SetAccess = private)
        pyObj % The underlying Python LineTracer object
        dim   % Dimension (2 or 3)
    end

    methods
        function obj = LineTracer(varargin)
            % CONSTRUCTOR
            %
            % Signatures:
            %   obj = LineTracer(vx, vy)
            %   obj = LineTracer(vx, vy, 'delta', d, 'start', s)
            %   obj = LineTracer(vx, vy, vz)
            %   obj = LineTracer(vx, vy, vz, 'delta', d, 'start', s)
            %
            % Arguments:
            %   vx, vy, vz: 2D or 3D Arrays representing vector field components.
            %               Must be convertable to single-precision float.
            %   delta:      (Optional) Grid spacing [dx, dy] or [dx, dy, dz].
            %   start:      (Optional) Physical coordinate of the grid origin (0,0,0).

            % 1. Identify inputs
            if nargin < 2
                error('pyfefi:LineTracer:Input', 'Must provide at least vx and vy components.');
            end

            vx = varargin{1};
            vy = varargin{2};
            vz = [];
            
            % Heuristic to detect 3D: Check if 3rd arg is a matching field component
            next_arg = 3;
            if nargin >= 3 && isnumeric(varargin{3})
                % If it has the same number of elements/shape as vx, assume it is vz
                if isequal(size(varargin{3}), size(vx))
                    vz = varargin{3};
                    next_arg = 4;
                end
            end

            % 2. Parse Options (delta, start)
            p = inputParser;
            addParameter(p, 'delta', []);
            addParameter(p, 'start', []);
            parse(p, varargin{next_arg:end});
            
            delta = p.Results.delta;
            start_pos = p.Results.start;

            % 3. Import Python Module
            try
                mod = py.importlib.import_module('pyfefi2');
                % Access submodule via package alias
                tracer_mod = mod.line_tracer; 
            catch
                % Fallback import attempt
                try
                     tracer_mod = py.importlib.import_module('pyfefi2.pyfefi_kernel.tracer');
                catch
                     error('pyfefi:LineTracer:Import', 'Could not import pyfefi2.line_tracer.');
                end
            end

            % 4. Instantiate Python Object
            % Note: C++ kernels expect float32 (single). Converting explicitly prevents errors.
            np_vx = py.numpy.array(single(vx));
            np_vy = py.numpy.array(single(vy));

            if isempty(vz)
                % --- 2D Case ---
                obj.dim = 2;
                if isempty(delta)
                    obj.pyObj = tracer_mod.LineTracer2(np_vx, np_vy);
                else
                    np_delta = py.numpy.array(single(delta));
                    np_start = py.numpy.array(single(start_pos));
                    obj.pyObj = tracer_mod.LineTracer2(np_vx, np_vy, np_delta, np_start);
                end
            else
                % --- 3D Case ---
                obj.dim = 3;
                np_vz = py.numpy.array(single(vz));
                if isempty(delta)
                    obj.pyObj = tracer_mod.LineTracer3(np_vx, np_vy, np_vz);
                else
                    np_delta = py.numpy.array(single(delta));
                    np_start = py.numpy.array(single(start_pos));
                    obj.pyObj = tracer_mod.LineTracer3(np_vx, np_vy, np_vz, np_delta, np_start);
                end
            end
        end

        function result = trace(obj, init, varargin)
            % TRACE Trace a single field line from a seed point.
            %
            % Args:
            %   init: [x, y] (for 2D) or [x, y, z] (for 3D) coordinate.
            %   Name-Value pairs (defaults):
            %       'step_size' (0.01), 'tol' (1e-6), 'max_iter' (5000), 
            %       'term_val' (1e-2), 'max_step' (1.0)
            %
            % Returns:
            %   Nx2 or Nx3 matrix of points along the line.

            kwargs = obj.parse_args(varargin{:});
            np_init = py.numpy.array(single(init));
            
            py_res = obj.pyObj.trace(np_init, kwargs);
            result = double(py_res);
        end

        function result = trace_many(obj, inits, varargin)
            % TRACE_MANY Trace multiple field lines in parallel.
            %
            % Args:
            %   inits: Mx2 or Mx3 matrix of seed points.
            %   (Same Name-Value pairs as trace)
            %
            % Returns:
            %   1xM Cell Array, where each cell contains the line matrix.

            kwargs = obj.parse_args(varargin{:});
            np_inits = py.numpy.array(single(inits));

            py_list = obj.pyObj.trace_many(np_inits, kwargs);
            
            % Convert Python list of numpy arrays to MATLAB cell array
            len = length(py_list);
            result = cell(1, len);
            for i = 1:len
                % Extract element (using python list indexing)
                % Note: py_list{i} in Matlab uses 1-based indexing for the cell wrapper
                result{i} = double(py_list{i});
            end
        end
        
        function result = find_roots(obj, inits, varargin)
            % FIND_ROOTS Trace lines and return endpoints (topology analysis).
            %
            % Args:
            %   inits: Mx2 or Mx3 matrix of seed points.
            %
            % Returns:
            %   Mx4xDim array containing endpoint data.
            
            kwargs = obj.parse_args(varargin{:});
            np_inits = py.numpy.array(single(inits));
            
            py_res = obj.pyObj.find_roots(np_inits, kwargs);
            result = double(py_res);
        end
        
        function result = find_open_close(obj, ends_flags, trace_flags, varargin)
            % FIND_OPEN_CLOSE Analyze topology (Open/Closed field lines).
            %
            % Args:
            %   ends_flags:  uint8 array (same shape as field) marking boundaries.
            %   trace_flags: uint8 array marking regions to trace.
            %   'report_num': (Optional) Frequency of progress reporting.
            
            [kwargs, has_report] = obj.parse_args(varargin{:});
            
            % If report_num was passed, we must include it. 
            % (Note: trace() crashes if report_num is passed, but find_open_close expects it if needed)
            % The kwargs struct logic below handles standard args.
            
            % Convert flags to numpy uint8
            np_ends = py.numpy.array(uint8(ends_flags));
            np_trace = py.numpy.array(uint8(trace_flags));
            
            py_res = obj.pyObj.find_open_close(np_ends, np_trace, kwargs);
            result = uint16(py_res); 
        end
    end

    methods (Access = private)
        function [kwargs, has_report_num] = parse_args(~, varargin)
            % Helper to parse common tracing options into a Python kwargs object
            p = inputParser;
            addParameter(p, 'step_size', 0.01);
            addParameter(p, 'tol', 1e-6);
            addParameter(p, 'tol_rel', 1e-6);
            addParameter(p, 'max_step', 1.0);
            addParameter(p, 'min_step', 1e-4);
            addParameter(p, 'max_iter', 5000);
            addParameter(p, 'min_dist', 0.0);
            addParameter(p, 'term_val', 1e-2);
            addParameter(p, 'report_num', 0); % Only for find_open_close
            
            parse(p, varargin{:});
            
            % Build struct for py.kwargs
            s = struct;
            s.step_size = single(p.Results.step_size);
            s.tol = single(p.Results.tol);
            s.tol_rel = single(p.Results.tol_rel);
            s.max_step = single(p.Results.max_step);
            s.min_step = single(p.Results.min_step);
            s.max_iter = int32(p.Results.max_iter);
            s.min_dist = single(p.Results.min_dist);
            s.term_val = single(p.Results.term_val);
            
            has_report_num = false;
            % Only include report_num if it is strictly positive (or required by context)
            % Since C++ `find_open_close` has a default for `report_num`, 
            % we can pass it if the user provided it.
            % However, passing `report_num` to `trace` causes a TypeError.
            % To be safe, we only add it to the struct if the caller intends to use it,
            % but this helper is generic.
            %
            % Refinement: We always check input arguments. If 'report_num' was explicitly 
            % passed by the user (checking p.Results isn't enough, check varargin), we include it.
            
            is_report_passed = any(strcmp(varargin, 'report_num'));
            if is_report_passed
                 s.report_num = uint32(p.Results.report_num);
                 has_report_num = true;
            end
            
            kwargs = py.kwargs(s);
        end
    end
end
