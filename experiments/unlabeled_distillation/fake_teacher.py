"""Stand-in for the DINO hub teacher in the tests (no download, tiny)."""

from types import SimpleNamespace

import torch

PATCH = 16
TEACHER_DIM = 32


class FakeTeacher:
    """Stands in for the DINO hub model: deterministic CLS + patch map from the image."""

    feature_dim = TEACHER_DIM
    model_name = "fake"

    config = SimpleNamespace(patch_size=PATCH)

    def __init__(self):
        torch.manual_seed(5)
        self.conv = torch.nn.Conv2d(3, TEACHER_DIM, PATCH, PATCH)

    def to(self, device):
        self.conv.to(device)
        return self

    def eval(self):
        pass

    @torch.no_grad()
    def extract_tokens(self, x):
        fmap = self.conv(x)
        return fmap.mean((2, 3)), fmap
