"""What train.py and evaluate.py have in common. Import after charger.env (Isaac Gym must come before torch)."""
import torch

from .agent import ResidualAgent
from .env import ChargerEnv
from .flow_policy import load_flow_policy
from .remote import Pi05
from .rollout import FlowCache, Runner


def add_arguments(p):
    p.add_argument('--flows', default='data/charger/flows.npz', help='written by cache_flows.py')
    p.add_argument('--flow_policy', default='checkpoints/charger/flow_policy.pt')
    p.add_argument('--pi05', default='checkpoints/charger/pi05.npz', help='only for base: pi05')
    p.add_argument('--pi05_memory', type=float, default=.65, help='fraction of the GPU memory for pi0.5')


def make_runner(cfg, a, seed):
    """Paths in `a` must be absolute: the simulator changes the working directory."""
    pi05 = cfg.base == 'pi05'
    env = ChargerEnv(FlowCache.ENVS, wrist_camera=pi05, seed=FlowCache.SIM_SEED)
    torch.manual_seed(seed)
    agent = ResidualAgent(cfg, load_flow_policy(a.flow_policy), env.device)
    if pi05:
        env.reset(0)                                                         # the simulator takes its memory before pi0.5 does
        pi05 = Pi05(a.pi05, a.pi05_memory)
    return Runner(env, agent, FlowCache(a.flows), pi05 or None)
