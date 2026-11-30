"""
Make an SB3 student of an exported policy, and compare the two.

    # exact weight copy, no data
    python humanoid/scripts/imitate.py copy --out logs/XBot_imitation_copy
    # behaviour cloning + DAgger from scratch
    python humanoid/scripts/imitate.py dagger --out logs/XBot_imitation_dagger
    # teacher vs student: falls, distance, heading
    python humanoid/scripts/imitate.py eval --student logs/XBot_imitation_dagger/student.zip

student.zip can be passed to train_mujoco.py --resume; add --heading_hold there so
training sees the same heading-hold command as the evaluation here.
"""
import argparse
import os
import sys

sys.modules['tensorflow'] = None  # see train_mujoco.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.imitation.bc_dagger import copy_actor, dagger, make_student
from humanoid.mujoco_rl.mujoco_humanoid_env import MujocoHumanoidEnv
from humanoid.scripts.eval_commands import load_policy
from humanoid.scripts.eval_walker import gate, policy_controller, run_episode

TEACHER = f'{LEGGED_GYM_ROOT_DIR}/logs/XBot_ppo/exported/policies/policy_example.pt'
XML_PATH = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/XBot-L-train.xml'
# Student passes if it matches the teacher this closely at every command.
MAX_RATIO_GAP = 0.1
MAX_HEADING_DEG = 5.0


def student_matches(teacher, student):
    """teacher/student: gate() results for the same command."""
    return bool(student['survival'] == 1.0
                and abs(student['disp_ratio'] - teacher['disp_ratio']) <= MAX_RATIO_GAP
                and student['max_heading_deg'] <= MAX_HEADING_DEG)


def evaluate(args):
    env = MujocoHumanoidEnv(XML_PATH, episode_length_s=args.episode_length_s)
    controllers = [policy_controller(load_policy(p)) for p in (args.teacher, args.student)]
    all_passed = True
    for cmd in args.commands:
        env.cmd_vx = cmd
        results = [gate([run_episode(env, c, seed) for seed in range(args.episodes)], cmd) for c in controllers]
        passed = student_matches(*results)
        all_passed &= passed
        for name, r in zip(('teacher', 'student'), results):
            print(f'cmd {cmd:+.2f} {name}: survive {r["survival"]:.0%} disp/cmd {r["disp_ratio"]:.2f} '
                  f'max heading {r["max_heading_deg"]:.1f} deg')
        print(f'cmd {cmd:+.2f} {"pass" if passed else "FAIL"}', flush=True)
    env.close()
    return 0 if all_passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['copy', 'dagger', 'eval'])
    parser.add_argument('--teacher', default=TEACHER)
    parser.add_argument('--out', help='output directory (copy, dagger)')
    parser.add_argument('--student', help='student .zip (eval)')
    parser.add_argument('--rounds', type=int, default=5, help='round 0 is behaviour cloning')
    parser.add_argument('--first_steps', type=int, default=200_000)
    parser.add_argument('--round_steps', type=int, default=50_000)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--commands', type=float, nargs='+', default=[0.2, 0.4, 0.6])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--episode_length_s', type=float, default=10.0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    if args.mode == 'eval':
        if not args.student:
            parser.error('eval needs --student')
        return evaluate(args)
    if not args.out:
        parser.error(f'{args.mode} needs --out')
    path = os.path.join(args.out, 'student.zip')
    if os.path.exists(path):
        parser.error(f'{path} already exists')
    os.makedirs(args.out, exist_ok=True)

    env = MujocoHumanoidEnv(XML_PATH, randomize_cmd=True, episode_length_s=args.episode_length_s)
    teacher = torch.jit.load(args.teacher, map_location='cpu').eval()
    model = make_student(env, seed=args.seed)
    if args.mode == 'copy':
        copy_actor(model, teacher)
    else:
        def on_round(model, record):
            model.save(os.path.join(args.out, f'student_round{record["round"]}'))
            print(record, flush=True)
        dagger(env, teacher, model, rounds=args.rounds, first_steps=args.first_steps,
               round_steps=args.round_steps, epochs=args.epochs, seed=args.seed, on_round=on_round)
    model.save(path)
    env.close()
    print(f'Saved {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
