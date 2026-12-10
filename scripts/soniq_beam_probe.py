"""Bench probe: what SONIQ's beam coordinates do to the stage (no sound, no transmitter).

`align` reads SONIQ's angle sign convention by setting X angle 2 / Y angle 3 deg, moving
10 mm along beam z, and reading the stage back in machine coordinates. On the bench
(10 Dec) machine x did not move at all. This prints every step so we can see which part
SONIQ ignores: the angles, the coordinate switch, the move, or the position read-back.

The stage moves +dz in z and comes back (in each of two orderings). Make sure the
hydrophone has room, and watch whether the stage visibly moves in x/y during the z moves
and what the positioner window says at the bottom (Machine / Beam Coordinates).

    .\\.venv\\Scripts\\python scripts\\soniq_beam_probe.py

--as-set: set the angles and Beam Coordinates by hand in SONIQ's Coordinate Settings
first; the probe then sets nothing, only moves along z and reads back in both systems.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openlifu_verification.soniq_client import SoniqClient  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dll")
    p.add_argument("--host", default="localhost")
    p.add_argument("--x-angle", type=float, default=2.0)
    p.add_argument("--y-angle", type=float, default=3.0)
    p.add_argument("--dz", type=float, default=10.0)
    p.add_argument("--as-set", action="store_true", help="use the angles and coordinates set by hand in SONIQ")
    a = p.parse_args()

    with SoniqClient(dll_path=a.dll, host=a.host) as s:
        def state(tag):
            pos = s.position()
            print(f"  {tag:<34} machine={bool(s.call('GetUseMachineCoordinates'))!s:<5} "
                  f"angles X {s.call('GetXAngle'):+.3f} Y {s.call('GetYAngle'):+.3f} Z {s.call('GetZAngle'):+.3f}  "
                  f"pos x {pos['x']:+9.4f} y {pos['y']:+9.4f} z {pos['z']:+9.4f}")
            return pos

        def machine_pos():
            s.call("SetUseMachineCoordinates", True)
            return state("  read in machine coords")

        start_machine = bool(s.call("GetUseMachineCoordinates"))
        start_angles = (s.call("GetXAngle"), s.call("GetYAngle"))
        print(f"axes (x, y, z) = {s.axes}")
        state("start")
        expect = {"X": a.dz * math.sin(math.radians(a.x_angle)), "Y": a.dz * math.sin(math.radians(a.y_angle))}
        print(f"a {a.dz:g} mm beam-z move should shift machine x or y by about {expect['X']:.3f} (X angle) "
              f"and {expect['Y']:.3f} mm (Y angle)\n")
        if a.as_set:
            b0 = state("as set in SONIQ, before move")
            s.move_abs(z=b0["z"] + a.dz)
            b1 = state(f"after z {a.dz:+g}")
            s.call("SetUseMachineCoordinates", True)
            state("  read in machine coords")
            s.call("SetUseMachineCoordinates", start_machine)
            s.move_abs(z=b0["z"])
            state("moved back")
            print(f"  -> reported move x {b1['x'] - b0['x']:+.4f}, y {b1['y'] - b0['y']:+.4f}; compare the "
                  "machine read-back above, and whether the stage moved sideways")
            return 0
        try:
            for order in ("angles then beam mode", "beam mode then angles"):
                print(f"== {order}")
                s.call("SetUseMachineCoordinates", True)
                m0 = state("machine coords, before")
                if order.startswith("angles"):
                    s.call("SetXAngle", a.x_angle); s.call("SetYAngle", a.y_angle)
                    s.call("SetUseMachineCoordinates", False)
                else:
                    s.call("SetUseMachineCoordinates", False)
                    s.call("SetXAngle", a.x_angle); s.call("SetYAngle", a.y_angle)
                b0 = state("beam coords, before move")
                s.move_abs(z=b0["z"] + a.dz)
                state(f"beam coords, after z {a.dz:+g}")
                m1 = machine_pos()
                print(f"  -> machine moved x {m1['x'] - m0['x']:+.4f}, y {m1['y'] - m0['y']:+.4f}, "
                      f"z {m1['z'] - m0['z']:+.4f} mm")
                s.call("SetUseMachineCoordinates", False)
                s.move_abs(z=b0["z"])
                state("beam coords, moved back")
                machine_pos()
                print()
        finally:
            s.call("SetXAngle", start_angles[0]); s.call("SetYAngle", start_angles[1])
            s.call("SetUseMachineCoordinates", start_machine)
            state("restored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
