"""Hoop configurations for the NAO basketball world.

LOW, MEDIUM, and HIGH are the supported configurations. Each run, randomize_hoops()
puts one of them at its calibrated spot and parks the other two outside the arena.
The selected label is ground truth for CNN training and evaluation.

place_hoops() puts any chosen setup in place. The controller uses it to photograph all
three setups from the same robot pose when it collects CNN training images.
"""

import random

# (label, DEF name, x, y, z, nominal rim height)
SETUPS = (
    ("LOW", "HOOP_LOW", 1.05, 0.85, -0.17, 0.76),
    ("MEDIUM", "HOOP_MEDIUM", 1.05, 0.95, 0.00, 0.93),
    ("HIGH", "HOOP_HIGH", 1.05, 1.15, 0.11, 1.04),
)
LABELS = tuple(setup[0] for setup in SETUPS)  # class order used by the CNN

PARK_X = 20.0
PARK_Y = 20.0

# Rim center relative to a hoop's translation, in world axes. The hoop Solids are rotated
# 90 degrees about x, so the rim's local (0, 0.93, 0.13) ends up at (0, -0.13, 0.93).
RIM_OFFSET = (0.0, -0.13, 0.93)
RIM_RADIUS = 0.10  # meters, from the rim's bounding spheres


def place_hoops(supervisor, label, dx=0.0, dy=0.0):
    """Put the hoop for `label` at its calibrated spot, shifted by (dx, dy) meters,
    and park the other two outside the arena. Returns a description of the setup."""
    if label not in LABELS:
        raise ValueError(f"Unknown hoop setup {label!r}; expected one of {LABELS}.")

    for i, (name, def_name, x, y, z, _rim_height) in enumerate(SETUPS):
        node = supervisor.getFromDef(def_name)

        if node is None:
            raise RuntimeError(
                f"Missing DEF {def_name} in Webots world."
            )

        translation = node.getField("translation")

        if translation is None:
            raise RuntimeError(
                f"{def_name} has no translation field."
            )

        if name == label:
            # Put the selected hoop at its calibrated position.
            translation.setSFVec3f([x + dx, y + dy, z])
        else:
            # Park the unused hoop outside the arena.
            translation.setSFVec3f([
                PARK_X + i * 2.0,
                PARK_Y,
                z
            ])

    _, def_name, x, y, z, rim_height = SETUPS[LABELS.index(label)]
    position = [x + dx, y + dy, z]

    return {
        "label": label,
        "def_name": def_name,
        "rim_height_m": rim_height,
        "position": position,
        "rim_center": [position[i] + RIM_OFFSET[i] for i in range(3)],
    }


def randomize_hoops(supervisor):
    """Select one of the three hoops at random and hide the others."""

    label = random.SystemRandom().choice(LABELS)
    setup = place_hoops(supervisor, label)

    print(
        f"HOOP_SETUP: class={setup['label']}, "
        f"def={setup['def_name']}, "
        f"rim_height_m={setup['rim_height_m']:.2f}"
    )

    return setup