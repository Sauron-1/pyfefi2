classdef Config < handle
    % PYFEFI2.CONFIG Wrapper for pyfefi2.Config
    
    properties
        PythonConfig % The underlying Python Config object
    end
    
    properties (Dependent)
        grid_size
        path
    end
    
    methods
        function obj = Config(varargin)
            % CONFIG Constructor
            % Usage: cfg = pyfefi2.Config('/path/to/fefi.input')
            
            pyfefi2.Data.ensureLoaded(); % Ensure library is loaded
            
            if nargin > 0 && (isa(varargin{1}, 'py.pyfefi2.config.Config') || isa(varargin{1}, 'py.pyfefi2.Config'))
                obj.PythonConfig = varargin{1};
            else
                % Pass arguments to Python constructor
                obj.PythonConfig = py.pyfefi2.Config(varargin{:});
            end
        end
        
        function units = get_units(obj, varargin)
            % GET_UNITS Returns a pyfefi2.Units wrapper
            % Usage: u = cfg.get_units('scaled', true)
            
            py_units = obj.PythonConfig.get_units(varargin{:});
            units = pyfefi2.Units(py_units);
        end
        
        function val = get(obj, key, default_val)
            % GET Retrieve a configuration value
            if nargin < 3
                default_val = py.None;
            end
            val = obj.PythonConfig.get(key, default_val);
            
            % Attempt conversion to native MATLAB types if simple
            try
                if isa(val, 'py.str')
                    val = char(val);
                elseif isa(val, 'py.int') || isa(val, 'py.float')
                    val = double(val);
                end
            catch
                % Keep as Python object if conversion fails or complex
            end
        end

        % Dependent properties for convenience
        function gs = get.grid_size(obj)
            gs = double(obj.PythonConfig.grid_size);
        end
        
        function p = get.path(obj)
            p = char(obj.PythonConfig.path);
        end
    end
end
