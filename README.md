# Second try

[![tests](https://github.com/Ilniczak/second-try/actions/workflows/tests.yml/badge.svg)](https://github.com/Ilniczak/second-try/actions/workflows/tests.yml)

A robot trained by imitation closes its hand on nothing and keeps going, carefully carrying air. It has no idea that
the grasp failed, although its own gripper knows: fingers that hold something stop before they reach the position they were told to reach.

This repository turns that gap into an alarm, compares it with a published way to notice failures, and measures what the robot
gains when it goes back and tries again.

![Left: the published robot misses the cube and carries on with an empty hand. Right: the same robot feels that nothing is there, goes back and picks it up](media/second-try.gif)

[Full film](media/second-try.mp4)

| On 500 new scenes, same trained policy, same 24 seconds | The cube is held at the end |
|---|---|
| As published | 86.2% |
| With a check on its own gripper | **93.0%** |

## The alarm

The policy is [ACT](https://arxiv.org/abs/2304.13705) for the two-armed ALOHA robot, trained by the LeRobot team and used here without any
retraining. The task: the right hand picks up a cube and passes it to the left one. I let it run 500 times on scenes that I had not used before. It
failed 82 times.

| What raises the alarm | Failures caught | Good runs disturbed |
|---|---|---|
| **Gripper: told to close, and nothing stops it** | **98.8%** | **1.0%** |
| Policy disagrees with its own earlier plan, limit set on 10 good runs | 97.6% | 31.6% |
| The same, with the best limit picked after seeing the answers | 86.6% | 3.8% |

The second row is my own short version of the idea behind [Rewind-IL](https://arxiv.org/abs/2604.16683), not the authors' code.
Their full method does more, for example it picks a safe place to go back to.

The gripper alarm needs no camera, no training and no extra computing. It is about 50 lines in `secondtry/hands.py`.

## What a second try is worth

When the alarm goes off, the robot opens its hands, returns to where it started and lets the same policy try again. When it has held the cube
in its left hand for a second, it stops and says "done". If 24 seconds pass without that, it says "not done". Every robot gets the same 500 new scenes and the same 24 seconds.

| Robot | Holds the cube at the end | 95% interval | Fails and does not know it |
|---|---|---|---|
| As published | 86.2% | 82.9 to 88.9% | 69 of 500 |
| Starts again every 8 seconds until a referee says "done" | 88.6% | 85.5 to 91.1% | cannot happen, the referee tells it |
| **Gripper alarm, no referee** | **93.0%** | 90.4 to 94.9% | **0 of 500** |

- The gripper alarm wins 43 scenes that the published robot loses and loses 9 that it wins (exact McNemar test, p = 0.000002).
- It also beats the robot with the referee, which knows the truth from the simulator (27 against 5, p = 0.0001). The reason is time: the referee robot
  finds out only after 8 seconds, the gripper robot in the moment when the fingers close on nothing.
- The 35 remaining failures end with "not done". For a person who looks after ten robots, that is a call for help instead of a missing part at the end of the line.
- Trying more often stops helping. With two or three tries every scene was solved, with four 9 of 18, with five or more 0 of 26.

I chose the settings on other scenes (1000 to 1499). My first full test had a mistake in the rule for "done": the referee robot could stop
while the right hand still touched the cube. I corrected it and ran everything again on scenes that nothing had seen before. Those are the numbers above.

## Does the sense exist on real robots?

A simulator could make this look easier than it is, so I looked at recordings of real robots: 1,079 public LeRobot
datasets made by people with the low-cost SO-100 and SO-101 arms, 27,739 episodes, 144 hours. No video is needed for the count, only two numbers per
frame: where the gripper was told to go and where it was.

- The fingers stop on something in 90% of the episodes. In the middle dataset they do so in every episode.
- To test the signal, 40 random episodes from 40 datasets were labelled from five pictures each. One turned out to be a simulation. In the 29 other cases where the signal
  said "holding" and the picture was clear, something was in the hand 28 times.
- It missed 4 of 32 real grasps: a cherry tomato, a sock, a marker and a cup held by its thin wall.

Claude Code looked at the pictures and wrote the labels, no second person has checked them. They are in `results/real_checked.csv`.

A side result: 161 of 24,576 demonstrations in datasets about grasping contain no grasp at all. The robot never moves, or the recording is
shorter than a second or ends too early. They are listed in `results/real_empty.csv`.

## What it cannot do

- **It does not feel bad aim.** In the harder task of the same robot, putting a peg into a socket, the hands hold their parts and miss each other. There the gripper
  caught 49% of the failures, with no false alarm in 63 good runs. A second try hardly helps either: over 300 new scenes the
  peg went in at least once in 26% of them instead of 24%, although a referee told the robot when to stop.
- **It does not feel very thin or very soft things**, as the real recordings show. It also needs an operator or a policy that squeezes a
  little harder than the object is wide.
- **It does not make the policy smarter.** In some places on the table the policy misses again and again. Then the robot
  uses up its time and says that it is not done.
- Nothing here was tested on a physical robot. The retry was measured in simulation, the signal in recordings.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m secondtry.trial --episodes 20      # a small test, downloads the policy (200 MB) first
.venv/bin/python -m secondtry.score                    # every number in this file, from results/
.venv/bin/python -m secondtry.real.look lerobot/svla_so100_stacking 55
```

The code is © 2026 Dominik Ilnicki, under the [MIT license](LICENSE), and was written with Claude Code. What it builds on is in [THIRD_PARTY.md](THIRD_PARTY.md).
