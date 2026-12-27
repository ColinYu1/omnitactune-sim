import torch


class EpisodeBuffer:
    """Whole episodes in one flat store on the GPU. Row start[e] + t holds the observation before action t of episode e,
    row start[e] + length[e] the final observation."""

    def __init__(self, capacity, fields, device, max_episodes=20000):
        """fields: {name: (shape, dtype)}"""
        self.data = {k: torch.zeros(capacity, *shape, dtype=dtype, device=device) for k, (shape, dtype) in fields.items()}
        self.capacity, self.max_episodes, self.device = capacity, max_episodes, device
        self.rows = self.episodes = 0
        self.start, self.length, self.success, self.total = torch.zeros(4, max_episodes, dtype=torch.long, device=device)

    def add(self, episode):
        n, e = episode['length'], self.episodes
        assert self.rows + n + 1 <= self.capacity and e < self.max_episodes, 'replay buffer is full'
        for k, v in self.data.items():
            v[self.rows:self.rows + len(episode[k])] = episode[k].to(v.dtype)
        self.start[e], self.length[e], self.success[e] = self.rows, n, int(episode['success'])
        self.total[e] = n + (self.total[e - 1] if e else 0)
        self.rows, self.episodes = self.rows + n + 1, e + 1

    def sample(self, batch):
        """Uniform over transitions -> (episode, time step)."""
        r = torch.randint(0, int(self.total[self.episodes - 1]), (batch,), device=self.device)
        e = torch.searchsorted(self.total[:self.episodes].contiguous(), r, right=True)
        return e, r - (self.total[e] - self.length[e])

    def state_dict(self):
        index = torch.stack([self.start, self.length, self.success, self.total])[:, :self.episodes]
        return dict(data={k: v[:self.rows].cpu() for k, v in self.data.items()}, index=index.cpu())

    def load_state_dict(self, s):
        self.episodes, self.rows = s['index'].shape[1], len(s['data']['reward'])
        for v, saved in zip((self.start, self.length, self.success, self.total), s['index']):
            v[:self.episodes] = saved.to(self.device)
        for k, v in s['data'].items():
            self.data[k][:self.rows] = v.to(self.device)
