from common.parsing import parse_inputdeck_commands

from .scalars import resolve_scalar as _resolve_scalar, update_variable

def find_total_steps(content: str) -> list[float]:
    """Sum resolved run lengths in command order, including literals and upto.

    This is a static summary, not an interpreter for loops or included files.
    The presence flag means at least one run length was resolved.
    """
    variables: dict[str, str] = {}
    total = 0.0
    found = False
    current_step: float | None = 0.0
    for command, arguments in parse_inputdeck_commands(content):
        if command == "variable":
            update_variable(arguments, variables)
        elif command == "clear":
            current_step = 0.0
        elif command == "read_restart":
            current_step = None
        elif command == "reset_timestep" and arguments:
            current_step = _resolve_scalar(arguments[0], variables)
        elif command == "run" and arguments:
            steps = _resolve_scalar(arguments[0], variables)
            if steps is not None and (steps < 0 or not steps.is_integer()):
                steps = None
            # Options after 'every' are quoted commands, not run keywords.
            options = arguments[1:]
            if "every" in options:
                options = options[:options.index("every")]
            if "upto" in options:
                steps = steps - current_step if steps is not None and current_step is not None else None
            if steps is not None and steps >= 0:
                total += steps
                found = True
                if current_step is not None:
                    current_step += steps
            else:
                current_step = None
    return [total, float(found)]
