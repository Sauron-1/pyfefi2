classdef InterpData < handle
    % PYFEFI2.INTERPDATA Wrapper for pyfefi2.InterpData
    
    properties
        PythonInterpData
    end
    
    properties (Dependent)
        x, y, z
    end
    
    methods
        function obj = InterpData(data_source, xs, ys, zs, varargin)
            % INTERPDATA Constructor
            
            pyfefi2.Data.ensureLoaded();
            
            % Unwrap data source
            if isa(data_source, 'pyfefi2.Data')
                py_src = data_source.PythonData;
            elseif isa(data_source, 'pyfefi2.Config')
                py_src = data_source.PythonConfig;
            elseif ischar(data_source) || isstring(data_source)
                % Assume path -> Config
                tmp_cfg = pyfefi2.Config(data_source);
                py_src = tmp_cfg.PythonConfig;
            else
                py_src = data_source;
            end
            
            % Smart conversion: Scalars stay scalars, Arrays become NumPy arrays
            % This prevents 0-d arrays which cause "TypeError: len() of unsized object"
            np_xs = obj.to_py(xs);
            np_ys = obj.to_py(ys);
            np_zs = obj.to_py(zs);
            
            obj.PythonInterpData = py.pyfefi2.InterpData(py_src, np_xs, np_ys, np_zs, varargin{:});
        end
        
        function val = get(obj, frame, name)
            args = py.tuple({int32(frame), name});
            getitem = py.getattr(obj.PythonInterpData, '__getitem__');
            val = double(getitem(args));
        end

        function val = time(obj, frame)
            val = double(obj.PythonInterpData.time(frame));
        end

        function val = interpolate(obj, points, frame, name)
            val = double(obj.PythonInterpData.interpolate(obj.to_py(points), frame, name));
        end

        function val = interp_raw(obj, points, frame, name)
            val = double(obj.PythonInterpData.interp_raw(obj.to_py(points), frame, name));
        end
        
        function varargout = subsref(obj, s)
            if strcmp(s(1).type, '()') && numel(s(1).subs) == 2
                val = obj.get(s(1).subs{1}, s(1).subs{2});
                if numel(s) > 1
                    varargout = {builtin('subsref', val, s(2:end))};
                else
                    varargout = {val};
                end
            else
                [varargout{1:nargout}] = builtin('subsref', obj, s);
            end
        end
        
        % Coordinate Getters
        function v = get.x(obj)
            v = double(py.getattr(obj.PythonInterpData, 'x'));
        end

        function v = get.y(obj)
            v = double(py.getattr(obj.PythonInterpData, 'y'));
        end

        function v = get.z(obj)
            v = double(py.getattr(obj.PythonInterpData, 'z'));
        end

        % Cache management
        function clear_cache(obj)
            obj.PythonInterpData.clear();
        end

        function clear_raw_cache(obj)
            obj.PythonInterpData.clear_raw();
        end
    end
    
    methods (Static, Access = private)
        function val = to_py(v)
            % Converts MATLAB variable to Python, preserving scalars as scalars
            if isscalar(v)
                % Pass directly; MATLAB converts scalar double to Python float
                val = v;
            else
                % Convert arrays/vectors to NumPy arrays
                val = py.numpy.array(v);
            end
        end
    end
end
