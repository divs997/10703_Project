"""Compare the streamed RL+BC gradient with direct autograd on uneven demonstration batches."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from scripts.midpoint_actor_critic import add_demonstration_gradient, grad_norm, last_logits
from scripts.bc_update_probe import demonstration_batches


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.upper = nn.Linear(3, 4)
        self.lower = nn.Linear(3, 4)

    def forward(self, x):
        return self.upper(x), self.lower(x), None, None, None, None


def check_contexts():
    """Independently inspect history and music bounds on both sides of the rolling window."""
    class Echo:
        music_sample_size = 8
        padding_size = 5

        def get_block_size(self):
            return 29

        def music_trans(self, music):
            return music

        def gpt_base(self, upper, lower, music):
            return upper, lower, music

    ids = torch.arange(261)
    codes = torch.stack([ids, 260-ids], dim=1)
    padded_frames = torch.arange(-40, 261*8+40)
    selected = [260, 1, 27, 28, 29, 105]
    seen = []
    for (upper, lower, frames), target in demonstration_batches(Echo(), padded_frames, codes, selected, 2):
        for i, (index, lower_target) in enumerate(target.tolist()):
            left = max(0, index-28)
            assert lower_target == 260-index
            assert torch.equal(upper[i], ids[left:index])
            assert torch.equal(lower[i], 260-ids[left:index])
            assert torch.equal(frames[i], torch.arange((left+1)*8-40, (index+1)*8+40))
            seen.append(index)
    assert sorted(seen) == sorted(selected)


def main():
    check_contexts()
    torch.manual_seed(42)
    actor = TinyHead().double()
    direct = deepcopy(actor)
    weight = .01
    states = torch.randn(5, 2, 3, dtype=torch.float64)
    targets = torch.randint(4, (5, 2))

    def policy_loss(head):
        return last_logits(head, states[:2]).square().mean()

    policy_loss(actor).backward()
    norm = grad_norm(actor)
    stats = add_demonstration_gradient(actor, [(states[:2], targets[:2]), (states[2:], targets[2:])], weight, norm)
    upper, lower, *_ = direct(states)
    bc = F.cross_entropy(upper[:, -1], targets[:, 0]) + F.cross_entropy(lower[:, -1], targets[:, 1])
    (policy_loss(direct) + weight*bc).backward()
    assert stats['bc_target_pairs'] == len(targets)
    assert abs(stats['bc_mean_pair_nll'] - bc.item()) < 1e-12
    for a, b in zip(actor.parameters(), direct.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-12, rtol=1e-12)
    print('Every actor gradient matches direct autograd for separately normalized RL and BC losses.')


if __name__ == '__main__':
    main()
