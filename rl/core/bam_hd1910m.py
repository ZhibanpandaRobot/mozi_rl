"""Register the ``hd1910M`` actuator key in BAM's actuator table.

``bam/hd1910M.json`` sets ``"actuator": "hd1910M"``. BAM resolves that key through
``bam.actuators.actuators``, which does not ship it. This module adds the key and
binds it to the BAM actuator whose control law matches ``LAW`` below. The binding
uses the law's constants rather than an upstream name, and it reuses BAM's own
factory unchanged, so the simulated dynamics are identical.

Import this module before any ``bam.model.load_model`` call on that JSON.
``rl.core.actuator`` and ``rl.core.mozi_actuator`` import it already.
"""
from bam.actuator import VoltageControlledActuator
from bam.actuators import actuators

NAME = "hd1910M"
# HD1910M firmware control law: supply voltage [V], internal gain, duty per (error x firmware Kp), duty cap.
LAW = {"vin": 7.4, "kp": 32.0, "error_gain": 0.166, "max_pwm": 0.97}


def _matches(actuator) -> bool:
    return isinstance(actuator, VoltageControlledActuator) and all(
        abs(float(getattr(actuator, key)) - value) < 1e-9 for key, value in LAW.items()
    )


def register() -> None:
    """Add ``NAME`` to BAM's actuator table; fail if the law is missing or ambiguous."""
    if NAME in actuators:
        return
    hits = [factory for key, factory in actuators.items() if _matches(factory())]
    if len(hits) != 1:
        raise RuntimeError(
            f"BAM has {len(hits)} actuators matching the {NAME} control law {LAW}; expected exactly 1. "
            "Check that the pinned BAM commit (62bd8ce1) is installed."
        )
    actuators[NAME] = hits[0]


register()
