from humanoid.mujoco_rl.mujoco_humanoid_env import JOINT_NAMES, TAU_LIMIT
from humanoid.scripts.check_torque_limits import SAFETY, check, main

URDF = '<robot>%s</robot>'
JOINT = '<joint name="%s" type="revolute"><limit lower="-1" upper="1" effort="%g" velocity="1"/></joint>'
MJCF = '<mujoco><actuator>%s</actuator></mujoco>'
MOTOR = '<motor name="%s" joint="%s" ctrllimited="true" ctrlrange="%g %g"/>'
EFFORT = TAU_LIMIT / SAFETY


def write(tmp_path, efforts=EFFORT, ranges=None, drop=None, extra=None, urdf_drop=None):
    ranges = [(-t, t) for t in TAU_LIMIT] if ranges is None else ranges
    urdf = ''.join(JOINT % (n, e) for n, e in zip(JOINT_NAMES, efforts) if n != urdf_drop)
    motors = ''.join(MOTOR % (n, n, lo, hi) for n, (lo, hi) in zip(JOINT_NAMES, ranges) if n != drop)
    if extra:
        motors += MOTOR % (extra, extra, -1, 1)
    (tmp_path / 'a.urdf').write_text(URDF % urdf)
    (tmp_path / 'a.xml').write_text(MJCF % motors)
    return str(tmp_path / 'a.urdf'), [str(tmp_path / 'a.xml')]


def test_consistent_files_pass(tmp_path):
    assert check(*write(tmp_path)) == []


def test_wide_mjcf_range_is_reported(tmp_path):
    ranges = [(-200.0, 200.0)] + [(-t, t) for t in TAU_LIMIT[1:]]
    problems = check(*write(tmp_path, ranges=ranges))
    assert len(problems) == 1 and JOINT_NAMES[0] in problems[0] and 'expected 85' in problems[0]


def test_asymmetric_range_is_reported(tmp_path):
    ranges = [(-TAU_LIMIT[0] + 5, TAU_LIMIT[0])] + [(-t, t) for t in TAU_LIMIT[1:]]
    assert 'not symmetric' in check(*write(tmp_path, ranges=ranges))[0]


def test_env_limit_off_the_urdf_is_reported(tmp_path):
    limits = TAU_LIMIT.copy()
    limits[2] = 200.0
    problems = check(*write(tmp_path), env_limits=limits)
    assert len(problems) == 1 and problems[0].startswith('env:')


def test_missing_and_duplicate_motors_and_missing_urdf_joint(tmp_path):
    assert 'has 0 motors' in check(*write(tmp_path, drop=JOINT_NAMES[3]))[0]
    assert 'has 2 motors' in check(*write(tmp_path, extra=JOINT_NAMES[3]))[0]
    assert 'no effort limit' in check(*write(tmp_path, urdf_drop=JOINT_NAMES[5]))[0]


def test_repository_files_fail_on_the_known_mjcf_mismatch():
    # The MJCF ctrlranges are 200 Nm on eight joints against 85 Nm in the env.
    problems = check()
    assert all('ctrlrange' in p for p in problems)
    assert not any(p.startswith('env:') or p.startswith('urdf:') for p in problems)


def test_missing_or_malformed_files_give_a_message_not_a_traceback(tmp_path, capsys):
    good_urdf, good_mjcf = write(tmp_path)
    bad = tmp_path / 'bad.xml'
    bad.write_text('<robot><joint')
    assert main(['--urdf', str(tmp_path / 'none.urdf'), '--mjcf', good_mjcf[0]]) == 2
    assert main(['--urdf', good_urdf, '--mjcf', str(tmp_path / 'none.xml')]) == 2
    assert main(['--urdf', str(bad), '--mjcf', good_mjcf[0]]) == 2
    err = capsys.readouterr().err
    assert 'none.urdf' in err and 'none.xml' in err and 'bad.xml' in err
