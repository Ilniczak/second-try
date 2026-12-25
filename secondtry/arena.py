"""The two ALOHA tasks from gym-aloha, stepped without drawing three pictures every time."""

import numpy as np
from gym_aloha.env import AlohaEnv
from gym_aloha.tasks import sim

DONE = 4  # the reward gym-aloha gives for a finished task


class Arena:
    def __init__(self, task):
        self.task = task
        kind = {"transfer_cube": sim.TransferCubeTask, "insertion": sim.InsertionTask}[task]
        kind.get_observation = lambda self, physics: {"qpos": self.get_qpos(physics), "images": {"top": np.zeros((1, 1, 3), np.uint8)}}
        self.env = AlohaEnv(task, obs_type="pixels_agent_pos")
        self.physics = self.env._env.physics

    def reset(self, seed):
        self.joints = self.env.reset(seed=seed)[0]["agent_pos"]

    def step(self, action):
        seen, reward, *_ = self.env.step(np.asarray(action, dtype=np.float32))
        self.joints = seen["agent_pos"]
        return reward

    def picture(self, height=480, width=640, camera="top"):
        return self.physics.render(height, width, camera_id=camera)

    def finished(self):
        """The left hand alone holds the cube in the air. For the insertion: the peg is in the socket.

        The original reward watches one finger and flickers while the cube is held, so it is not used for the final check.
        """
        if self.task == "insertion":
            return self.env._env.task.get_reward(self.physics) == DONE
        if self.physics.data.qpos[18] < 0.1:
            return False
        model, data = self.physics.model, self.physics.data
        touching = {model.id2name(g, "geom") for c in data.contact[: data.ncon] for g in (c.geom1, c.geom2)}
        return not any(name.startswith("vx300s_right") for name in touching)

    def objects(self):
        return self.physics.data.qpos[16:].copy()
