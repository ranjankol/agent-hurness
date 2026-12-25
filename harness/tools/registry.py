"""Tool registry: 
                 store tools,
                 generate schema,
                 dispatch tools
                 """

from dataclasses import dataclass
from typing import Any, Callable, get_type_hints
from pydantic import TypeAdapter
import inspect

@dataclass
class Tool:
    """A registered tool - wraps a python function with its metadata and  schema."""
    name: str
    description: str
    func: Callable
    schema: dict

class ToolRegistry:
    """Hold tools , expose there schema and dispatch incoming calls"""
    def __init__(self)-> None:
        # Initialize the tool registry with an empty dictionary to hold registered tools.
        # Tools indexed by ame for O(1) dispatched lookup.
        self._tools: dict[str, Tool] = {}

    def register_tool(self, tool:Tool) -> None  :
        """Register a tool with the registry."""
        self._tools[tool.name] = tool
        
    def get_schemas(self) -> list[dict]:
        """Return the list of tools schema in OpenAI tools= format."""
        # Wrap each tool's schema in OpenAI required {"type":"function"} envelop
        return [
            {
                "type": "function",
                "function":{
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema
                }
            }
            for tool in self._tools.values()
        ]

    def dispatch(self, name:str, arguments:dict[str, Any]) -> str:
        """Call the name tool with the provided arguments and return the result as a string."""
        if name not in self._tools:
            raise ValueError(f"Tool '{name}' is not registered.")
        
        tool = self._tools[name]
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a dictionary.")

        signature = inspect.signature(tool.func)
        parameters = signature.parameters
        supplied = set(arguments)
        known = set(parameters)
        unexpected = supplied - known
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise ValueError(f"Unexpected argument(s) for tool '{name}': {names}")

        validated: dict[str, Any] = {}
        for parameter_name, parameter in parameters.items():
            if parameter_name not in arguments:
                if parameter.default is inspect.Parameter.empty:
                    if parameter.kind not in (
                        inspect.Parameter.VAR_POSITIONAL,
                        inspect.Parameter.VAR_KEYWORD,
                    ):
                        raise ValueError(
                            f"Missing required argument '{parameter_name}' for tool '{name}'."
                        )
                continue

            value = arguments[parameter_name]
            annotation = getattr(tool.func, "__annotations__", {}).get(parameter_name, Any)
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                annotation = list[annotation]
            elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
                annotation = dict[str, annotation]
            validated[parameter_name] = TypeAdapter(annotation).validate_python(value)

        positional: list[Any] = []
        keyword: dict[str, Any] = {}
        for parameter_name, parameter in parameters.items():
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                positional.extend(validated.get(parameter_name, []))
            elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
                keyword.update(validated.get(parameter_name, {}))
            elif parameter_name in validated:
                if parameter.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    # Positional-only parameters are positional; ordinary parameters
                    # remain keywords to preserve their names.
                    if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                        positional.append(validated[parameter_name])
                    else:
                        keyword[parameter_name] = validated[parameter_name]
                else:
                    keyword[parameter_name] = validated[parameter_name]

        bound = signature.bind_partial(*positional, **keyword)
        bound.apply_defaults()
        # Bind defaults and positional-only values again correctly.
        args: list[Any] = []
        for parameter_name, parameter in parameters.items():
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                args.append(bound.arguments[parameter_name])
            elif parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                args.extend(bound.arguments.get(parameter_name, []))

        kwargs = {
            key: bound.arguments[key]
            for key, parameter in parameters.items()
            if key in bound.arguments
            and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        for parameter_name, parameter in parameters.items():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                kwargs.update(bound.arguments.get(parameter_name, {}))

        return str(tool.func(*args, **kwargs))


registry = ToolRegistry()


def tool(func: Callable) -> Callable:
    """
    Decorator: register a function as a tool.
    Reads the function's name, docstring, and type-hinted parameters
    to build the OpenAI tool schema. Adds it to the global registry.
    """
    # Step 1: extract metadata from the function itself.
    name = func.__name__
    description = inspect.getdoc(func) or ""

    # Step 2: build an OpenAI-compatible object schema from the signature.
    try:
        annotations = get_type_hints(func, include_extras=True)
    except (NameError, TypeError):
        annotations = getattr(func, "__annotations__", {})

    properties: dict[str, dict] = {}
    required: list[str] = []
    definitions: dict[str, dict] = {}
    for parameter_name, parameter in inspect.signature(func).parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = annotations.get(parameter_name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            annotation = Any
        parameter_schema = TypeAdapter(annotation).json_schema()
        if "$defs" in parameter_schema:
            definitions.update(parameter_schema.pop("$defs"))
        properties[parameter_name] = parameter_schema
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter_name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    if definitions:
        schema["$defs"] = definitions

    # Step 3: register the tool in the global registry.
    registry.register_tool(Tool(
        name=name,
        description=description,
        func=func,
        schema=schema,
    ))

    # Step 4: return the function unchanged so it can still be called directly.
    return func
