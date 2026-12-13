import inspect
from brax.training.agents.ppo import train
from mujoco_playground.config import locomotion_params
sig = inspect.signature(train.train)
print([p for p in sig.parameters])
print(locomotion_params.brax_ppo_config("G1JoystickFlatTerrain"))
