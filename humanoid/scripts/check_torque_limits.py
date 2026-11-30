"""
Check that the torque limits of the 12 leg joints agree across the URDF, the
MJCF files and the training environment.

Pass rule (written before the script was first run):
  For every leg joint in JOINT_NAMES, and for each of the MJCF files, all of
      urdf effort * SAFETY (0.85, humanoid_config.safety.torque_limit),
      env TAU_LIMIT (mujoco_humanoid_env.py),
      MJCF <motor> ctrlrange (both ends, symmetric)
  are equal within 1e-6 Nm, and every joint has exactly one motor. Any
  difference, missing joint or asymmetric range is a failure and the exit code
  is 1. Only the legs are checked: the arms and neck are not driven by the env.

Usage:
    python humanoid/scripts/check_torque_limits.py
    python humanoid/scripts/check_torque_limits.py --urdf A.urdf --mjcf B.xml C.xml
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.mujoco_rl.mujoco_humanoid_env import JOINT_NAMES, TAU_LIMIT

SAFETY = 0.85
TOLERANCE = 1e-6
ROBOT_DIR = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot'
URDF = f'{ROBOT_DIR}/urdf/XBot-L.urdf'
MJCFS = [f'{ROBOT_DIR}/mjcf/{name}' for name in ('XBot-L.xml', 'XBot-L-train.xml', 'XBot-L-terrain.xml')]


def parse(path):
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError(f'{path}: not valid XML ({error})') from error


def urdf_efforts(path):
    """{joint name: effort} for every joint that has one."""
    efforts = {}
    for joint in parse(path).iter('joint'):
        limit = joint.find('limit')
        if limit is not None and limit.get('effort') is not None:
            efforts[joint.get('name')] = float(limit.get('effort'))
    return efforts


def mjcf_ranges(path):
    """{joint name: [(low, high), ...]} over every <motor> that drives it."""
    ranges = {}
    for motor in parse(path).iter('motor'):
        values = [float(v) for v in motor.get('ctrlrange', '').split()]
        ranges.setdefault(motor.get('joint'), []).append(tuple(values) if len(values) == 2 else None)
    return ranges


def check(urdf_path=URDF, mjcf_paths=MJCFS, env_limits=None, names=JOINT_NAMES):
    """Return a list of problem strings; empty means the rule passes."""
    env_limits = dict(zip(names, TAU_LIMIT if env_limits is None else env_limits))
    efforts = urdf_efforts(urdf_path)
    problems = []
    for name in names:
        if name not in efforts:
            problems.append(f'urdf: no effort limit for {name}')
            continue
        expected = SAFETY * efforts[name]
        if abs(env_limits[name] - expected) > TOLERANCE:
            problems.append(f'env: {name} TAU_LIMIT {env_limits[name]:g} Nm, '
                            f'urdf {efforts[name]:g} x {SAFETY} = {expected:g} Nm')
        for path in mjcf_paths:
            label = os.path.basename(path)
            motors = mjcf_ranges(path).get(name, [])
            if len(motors) != 1:
                problems.append(f'{label}: {name} has {len(motors)} motors, expected 1')
            elif motors[0] is None:
                problems.append(f'{label}: {name} has no ctrlrange')
            elif abs(motors[0][0] + motors[0][1]) > TOLERANCE:
                problems.append(f'{label}: {name} ctrlrange {motors[0]} is not symmetric')
            elif abs(motors[0][1] - expected) > TOLERANCE:
                problems.append(f'{label}: {name} ctrlrange +-{motors[0][1]:g} Nm, expected {expected:g} Nm')
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--urdf', default=URDF)
    parser.add_argument('--mjcf', nargs='+', default=MJCFS)
    args = parser.parse_args(argv)
    try:
        problems = check(args.urdf, args.mjcf)
    except (OSError, ValueError) as error:
        print(f'cannot read model files: {error}', file=sys.stderr)
        return 2
    for p in problems:
        print(p)
    print(f'torque limits: {"FAIL" if problems else "pass"} ({len(problems)} problems, '
          f'{len(JOINT_NAMES)} joints, {len(args.mjcf)} MJCF files)')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
