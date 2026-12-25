import pytest
import torch


@pytest.fixture(autouse=True)
def setup_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
