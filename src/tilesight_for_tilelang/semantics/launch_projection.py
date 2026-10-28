"""Detach capture-owned launch facts before program composition."""
from .model_facts import Launch
from .value_binding import number


def project_launch(device):
    grid = tuple((axis, number(extent, {})) for axis, extent in zip(
        ('blockIdx.x', 'blockIdx.y', 'blockIdx.z'), device.grid))
    issues = tuple((axis, 'launch_extent_unresolved') for axis, n in grid if type(n) is not int or n <= 0)
    return Launch('main', grid, device.thread_count, device.dynamic_shared_bytes), issues
