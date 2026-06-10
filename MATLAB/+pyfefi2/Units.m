classdef Units < handle
    % PYFEFI2.UNITS Wrapper for pyfefi2.units.Units
    
    properties
        PythonUnits
    end
    
    methods
        function obj = Units(varargin)
            % UNITS Constructor
            % Can be initialized with a python object or arguments for the python constructor.
            
            pyfefi2.Data.ensureLoaded();
            
            if nargin == 1 && (isa(varargin{1}, 'py.pyfefi2.units.Units') || isa(varargin{1}, 'py.pyfefi2.Units'))
                obj.PythonUnits = varargin{1};
            else
                obj.PythonUnits = py.pyfefi2.units.Units(varargin{:});
            end
        end
        
        function val = get(obj, name)
            % GET Retrieve unit value by name (e.g., 'm', 'B_norm')
            getitem = py.getattr(obj.PythonUnits, '__getitem__');
            val = double(getitem(name));
        end
        
        function varargout = subsref(obj, s)
            % SUBSREF Overload to allow obj.name or obj('name') access
            
            switch s(1).type
                case '.'
                    % Allow accessing unit values as properties: units.m
                    try
                        % First check if it is a method/property of the MATLAB class
                        [varargout{1:nargout}] = builtin('subsref', obj, s);
                    catch
                        % If not, try fetching from Python units
                        name = s(1).subs;
                        try
                            val = obj.get(name);
                            varargout = {val};
                        catch
                            error('Property or Unit ''%s'' not found.', name);
                        end
                    end
                    
                case '()'
                    % Allow dictionary-style access: units('m')
                    if numel(s(1).subs) == 1
                        name = s(1).subs{1};
                        varargout = {obj.get(name)};
                    else
                        [varargout{1:nargout}] = builtin('subsref', obj, s);
                    end
                    
                otherwise
                    [varargout{1:nargout}] = builtin('subsref', obj, s);
            end
        end
    end
end
