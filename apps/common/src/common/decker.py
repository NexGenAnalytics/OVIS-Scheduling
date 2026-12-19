from common.deck_validation import read_scalar, resolved_arguments, validate_static_deck
from common.feature import Feature
from common.scalars import resolve_scalar, resolve_token, with_variables
from common.settings import ATOM_MAP_STYLES, KSPACE_FIELDS, KSPACE_STYLES, base_style, define_resource_settings
from common.workload import define_workload, workload_feature_names

# Fixed order shared by training and prediction. Never derive it from a dataset.
PAIR_STYLES = (
    "born/coul/long", "gran/hertz/history", "gran/hooke/history",
    "hybrid", "hybrid/overlay", "hybrid/scaled",
    "lj/cut", "lj/cut/coul/cut", "lj/cut/coul/debye",
    "lj/cut/coul/dsf", "lj/cut/coul/long", "lj/cut/opt",
    "lj/expand", "lj/gromacs", "lj/long/coul/long", "lj/smooth/linear",
    "lj96/cut", "mie/cut", "morse", "soft", "sw", "tersoff", "yukawa",
    "eam", "eam/alloy", "eam/fs", "airebo", "airebo/morse", "rebo", "reaxff",
    "meam", "snap", "pace", "table", "dpd", "dpd/tstat", "granular",
    "buck", "buck/coul/cut", "buck/coul/long", "coul/cut", "coul/long",
    "other", "missing",
)

UNITS_STYLES = ("lj", "metal", "real", "si", "cgs", "electron", "micro", "nano", "other", "missing")
ATOM_STYLES = ("atomic", "bond", "charge", "full", "sphere", "angle", "molecular",
               "hybrid", "ellipsoid", "dipole", "body", "line", "tri", "template",
               "electron", "peri", "spin", "other", "missing")
HYBRID_STYLES = ("hybrid", "hybrid/overlay", "hybrid/scaled")
MANY_BODY_STYLES = {"sw", "tersoff", "eam", "eam/alloy", "eam/fs", "airebo", "airebo/morse", "rebo", "reaxff", "meam", "snap", "pace"}

# Ordered from most specific to most general; first matching family wins.
SIMULATION_FAMILIES = (
    "granular", "rigid", "bonded", "particle_exchange", "nonequilibrium",
    "many_body", "electrostatic", "simple_fluid", "other",
)

# Positions in arguments AFTER the style name (or AFTER I, J for pair_coeff).
# Only cutoff distances belong here, never damping, stiffness or energy values.
_CUTOFF_POSITIONS = {
    "born/coul/long": ((0, 1), (5,)),
    "lj/cut": ((0,), (2,)),
    "lj/cut/coul/cut": ((0, 1), (2, 3)),
    "lj/cut/coul/debye": ((1, 2), (2, 3)),
    "lj/cut/coul/dsf": ((1, 2), (2, 3)),
    "lj/cut/coul/long": ((0, 1), (2,)),
    "lj/expand": ((0,), (3,)),
    "lj/gromacs": ((1,), (3,)),
    "lj/long/coul/long": ((2, 3), (2, 3)),
    "lj/smooth/linear": ((0,), (2,)),
    "lj96/cut": ((0,), (2,)),
    "mie/cut": ((0,), (4,)),
    "morse": ((0,), (3,)),
    "soft": ((0,), (1,)),
    "yukawa": ((1,), (1,)),
    "buck": ((0,), (3,)),
    "buck/coul/cut": ((0, 1), (3, 4)),
    "buck/coul/long": ((0, 1), (3,)),
    "coul/cut": ((0,), (0,)),
    "coul/long": ((0,), ()),
    "dpd": ((1,), (2,)),
    "dpd/tstat": ((2,), (1,)),
}

def find_simulation_family(inputdeck: list[Feature], styles: tuple[str, ...]) -> str:
    """Infer one coarse workload family from commands and pair styles, without file names."""
    styles = set(styles)
    fixes = {
        base_style(feature.arguments[2])
        for feature in inputdeck
        if feature.command == "fix" and len(feature.arguments) >= 3
    }
    if any(style.startswith("gran/") or style == "granular" for style in styles) or "pour" in fixes:
        return "granular"
    if any(style == "rigid" or style.startswith("rigid/") for style in fixes):
        return "rigid"
    if any(feature.command == "bond_style" and feature.arguments
           and feature.arguments[0] != "none" for feature in inputdeck):
        return "bonded"
    if fixes & {"deposit", "evaporate"}:
        return "particle_exchange"
    if fixes & {"deform", "viscosity", "thermal/conductivity", "addforce", "nvt/sllod"}:
        return "nonequilibrium"
    if styles & MANY_BODY_STYLES:
        return "many_body"
    if (any("coul" in style or style == "yukawa" for style in styles)
            or any(feature.command == "kspace_style" and feature.arguments
                   and feature.arguments[0] != "none" for feature in inputdeck)):
        return "electrostatic"
    if styles & _CUTOFF_POSITIONS.keys():
        return "simple_fluid"
    return "other"

def _pair_style_sections(arguments: list[str]) -> list[tuple[str, list[str]]]:
    """Separate known hybrid substyles, keeping their arguments together."""
    if not arguments:
        return []
    style = base_style(arguments[0])
    if style not in HYBRID_STYLES:
        return [(style, arguments[1:])]
    starts = [i for i in range(1, len(arguments))
              if base_style(arguments[i]) in PAIR_STYLES
              and arguments[i] not in ("other", "missing")]
    sections = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(arguments)
        if style == "hybrid/scaled" and index + 1 < len(starts):
            end -= 1  # The next substyle's scale factor is not a cutoff.
        sections.append((base_style(arguments[start]), arguments[start + 1:end]))
    return sections

def find_interaction_cutoff(inputdeck: list[Feature]) -> list[float]:
    """Return [largest resolved explicit cutoff, found] across all phases.

    Includes supported global and per-type cutoffs in the deck's distance units.
    Potential-file and particle-radius cutoffs are left missing, not guessed.
    """
    cutoffs = []
    active_styles: list[str] = []
    hybrid = False

    for feature, variables in with_variables(inputdeck):
        if feature.command not in ("pair_style", "pair_coeff"):
            continue
        arguments = resolved_arguments(feature, variables)

        candidates = []
        if feature.command == "pair_style":
            sections = _pair_style_sections(arguments)
            active_styles = [style for style, _ in sections]
            hybrid = bool(arguments and base_style(arguments[0]) in HYBRID_STYLES)
            for style, values in sections:
                positions = _CUTOFF_POSITIONS.get(style, ((), ()))[0]
                candidates.extend(values[i] for i in positions if i < len(values))
        elif feature.command == "pair_coeff" and len(arguments) >= 3:
            values = arguments[2:]
            if hybrid:
                style = base_style(values[0])
                values = values[1:]
                if active_styles.count(style) > 1:
                    values = values[1:]  # Repeated substyles require an instance index.
            elif active_styles:
                style = active_styles[0]
            else:
                continue
            if style not in active_styles:
                continue
            positions = _CUTOFF_POSITIONS.get(style, ((), ()))[1]
            candidates.extend(values[i] for i in positions if i < len(values))

        for candidate in candidates:
            value = read_scalar(candidate, variables)
            if value is not None and value > 0:
                cutoffs.append(value)

    return [max(cutoffs), 1.0] if cutoffs else [0.0, 0.0]

def find_pair_styles(inputdeck: list[Feature]) -> tuple[str, ...]:
    """Collect styles across phases, including known hybrid substyles."""
    styles = []
    for feature, variables in with_variables(inputdeck):
        if feature.command != "pair_style" or not feature.arguments:
            continue
        arguments = [resolve_token(arg, variables) or arg for arg in feature.arguments]
        style = base_style(arguments[0])
        styles.append(style)
        if style in HYBRID_STYLES:
            styles.extend(base_style(arg) for arg in arguments[1:] if base_style(arg) in PAIR_STYLES)
    return tuple(styles)

def find_density(inputdeck: list[Feature]) -> list[float]:
    """Return [initial LJ lattice reduced density, found], or [0, 0].

    Non-LJ lattice scales are distances, not densities. This is a lattice
    density feature, not a reconstruction of density after atom/box changes.
    """
    if find_units(inputdeck) != "lj":
        return [0.0, 0.0]

    for feature, variables in with_variables(inputdeck):
        arguments = feature.arguments
        if feature.command == "lattice" and len(arguments) >= 2:
            if arguments[0] == "none":
                continue
            density = read_scalar(arguments[1], variables, feature)
            if density is not None and density > 0:
                return [density, 1.0]
            return [0.0, 0.0]
    return [0.0, 0.0]

def find_total_steps(inputdeck: list[Feature]) -> list[float]:
    """Sum resolved run lengths in command order, including literals and upto.

    This is a static summary, not an interpreter for loops or included files.
    The presence flag means at least one run length was resolved.
    """
    total = 0.0
    found = False
    current_step: float | None = 0.0
    for feature, variables in with_variables(inputdeck):
        if feature.command == "clear":
            current_step = 0.0
        elif feature.command == "read_restart":
            current_step = None
        elif feature.command == "reset_timestep" and feature.arguments:
            current_step = resolve_scalar(feature.arguments[0], variables)
        elif feature.command == "run" and feature.arguments:
            steps = resolve_scalar(feature.arguments[0], variables)
            if steps is not None and (steps < 0 or not steps.is_integer()):
                steps = None
            # Options after 'every' are quoted commands, not run keywords.
            options = feature.arguments[1:]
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

def find_units(inputdeck: list[Feature]) -> str:
    """Value of the LAMMPS `units` command."""
    for feature, variables in with_variables(inputdeck):
        if feature.command == "units" and feature.arguments:
            return resolve_token(feature.arguments[0], variables) or "other"
    return "lj"  # LAMMPS default.

def find_atom_style(inputdeck: list[Feature]) -> str:
    """Value of the LAMMPS `atom_style` command."""
    for feature, variables in with_variables(inputdeck):
        if feature.command == "atom_style" and feature.arguments:
            return " ".join(resolve_token(arg, variables) or "other" for arg in feature.arguments)
    return "atomic"  # LAMMPS default.

def _normalize_units(value: str) -> list[float]:
    """Encode all standard unit systems plus explicit fallback categories."""
    normalized = value if value in UNITS_STYLES else "other"
    return [float(normalized == category) for category in UNITS_STYLES]

def _normalize_style(value: str) -> list[float]:
    """Encode atom styles, including components of a hybrid atom style."""
    normalized = {style if style in ATOM_STYLES else "other" for style in value.split()}
    return [float(category in normalized) for category in ATOM_STYLES]

def _normalize_pair_styles(values: tuple[str, ...]) -> list[float]:
    normalized = {value if value in PAIR_STYLES else "other" for value in values}
    if not normalized:
        normalized.add("missing")
    return [float(category in normalized) for category in PAIR_STYLES]

def define_deck(inputdeck: list[Feature]) -> list[float]:
    """Return a stable, entirely numeric model vector for an input deck."""
    validate_static_deck(inputdeck)
    atom_mapping, long_range_settings = define_resource_settings(inputdeck)
    workload = define_workload(inputdeck)
    pair_styles = find_pair_styles(inputdeck)
    family = find_simulation_family(inputdeck, pair_styles)
    # Order must match DECK_FEATURE_NAMES.
    return [
        *find_total_steps(inputdeck),
        *_normalize_units(find_units(inputdeck)),
        *_normalize_style(find_atom_style(inputdeck)),
        *_normalize_pair_styles(pair_styles),
        *find_density(inputdeck),
        *[float(family == name) for name in SIMULATION_FAMILIES],
        *find_interaction_cutoff(inputdeck),
        *atom_mapping,
        *long_range_settings,
        *(value for values in workload.values() for value in values),
    ]

# Named, dataset-independent columns make the schema inspectable and testable.
DECK_FEATURE_NAMES = (
    "total_steps", "total_steps.present",
    *(f"units.{style}" for style in UNITS_STYLES),
    *(f"atom_style.{style}" for style in ATOM_STYLES),
    *(f"pair_style.{style}" for style in PAIR_STYLES),
    "density", "density.present",
    *(f"simulation_family.{family}" for family in SIMULATION_FAMILIES),
    "interaction_cutoff", "interaction_cutoff.present",
    *(f"atom_mapping.{style}" for style in ATOM_MAP_STYLES),
    *(f"long_range.style.{style}" for style in KSPACE_STYLES),
    *(f"long_range.{field}{suffix}" for field in KSPACE_FIELDS for suffix in ("", ".present")),
    *(f"{group}.{name}" for group, names in workload_feature_names().items() for name in names),
)
