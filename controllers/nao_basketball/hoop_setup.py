
"""Randomly select one of two basketball hoop configurations.

LOW and MEDIUM are the two supported hoop configurations.
The selected label is ground truth for CNN training.
"""

import random

# (label, DEF name, x, y, z, nominal rim height)
SETUPS = (
    ("LOW", "HOOP_LOW", 1.05, 0.97, -0.17, 0.76),
    ("MEDIUM", "HOOP_MEDIUM", 1.05, 1.30, 0.00, 0.93),
)

PARK_X = 20.0
PARK_Y = 20.0


def randomize_hoops(supervisor):
    """Select one of two hoops and hide the other."""

    chosen = random.SystemRandom().choice(SETUPS)

    for i, setup in enumerate(SETUPS):
        label, def_name, x, y, z, rim_height = setup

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

        if chosen[1] == def_name:
            # Put selected hoop at its calibrated position.
            translation.setSFVec3f([x, y, z])
        else:
            # Park the unused hoop outside the arena.
            translation.setSFVec3f([
                PARK_X + i * 2.0,
                PARK_Y,
                z
            ])

    label, def_name, x, y, z, height = chosen

    print(
        f"HOOP_SETUP: class={label}, "
        f"def={def_name}, "
        f"rim_height_m={height:.2f}"
    )

    return {
        "label": label,
        "def_name": def_name,
        "rim_height_m": height,
        "position": [x, y, z],
    }
