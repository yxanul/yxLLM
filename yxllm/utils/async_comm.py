import torch
import torch.distributed as dist
from typing import Optional, List
from contextlib import contextmanager


class AsyncCommManager:
    def __init__(self):
        self.pending_ops: List[dist.Work] = []
        self.comm_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
    
    def clear_pending(self):
        for work in self.pending_ops:
            work.wait()
        self.pending_ops.clear()
    
    def add_pending(self, work: dist.Work):
        self.pending_ops.append(work)


# Global manager instance
_async_comm_manager = AsyncCommManager()


@contextmanager
def async_comm_stream():
    if _async_comm_manager.comm_stream is not None:
        with torch.cuda.stream(_async_comm_manager.comm_stream):
            yield
    else:
        yield


def async_all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM, group=None) -> Optional[dist.Work]:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return None
    
    with async_comm_stream():
        work = dist.all_reduce(tensor, op=op, group=group, async_op=True)
        _async_comm_manager.add_pending(work)
        return work


def async_all_gather(output_tensors: List[torch.Tensor], input_tensor: torch.Tensor, group=None) -> Optional[dist.Work]:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        output_tensors[0].copy_(input_tensor)
        return None
    
    with async_comm_stream():
        work = dist.all_gather(output_tensors, input_tensor, group=group, async_op=True)
        _async_comm_manager.add_pending(work)
        return work


def async_reduce_scatter(output: torch.Tensor, input_list: List[torch.Tensor], op=dist.ReduceOp.SUM, group=None) -> Optional[dist.Work]:
    if dist.get_world_size() <= 1:
        output.copy_(input_list[0])
        return None
    
    with async_comm_stream():
        work = dist.reduce_scatter(output, input_list, op=op, group=group, async_op=True)
        _async_comm_manager.add_pending(work)
        return work


def wait_for_comm(work: Optional[dist.Work]):
    if work is not None:
        work.wait()
        # Remove from pending list
        if work in _async_comm_manager.pending_ops:
            _async_comm_manager.pending_ops.remove(work)


def sync_comm_stream():
    if _async_comm_manager.comm_stream is not None:
        torch.cuda.current_stream().wait_stream(_async_comm_manager.comm_stream)


def optimized_all_gather_concat(input_tensor: torch.Tensor, dim: int = -1, group=None) -> torch.Tensor:
    if not dist.is_initialized():
        return input_tensor
        
    world_size = dist.get_world_size()
    if world_size <= 1:
        return input_tensor
    
    # Prepare output tensors
    output_tensors = [torch.empty_like(input_tensor) for _ in range(world_size)]
    
    # Use async all_gather for better NCCL performance
    with async_comm_stream():
        work = dist.all_gather(output_tensors, input_tensor, group=group, async_op=True)
        work.wait()  # Must wait before concatenation
    
    # Concatenate results
    return torch.cat(output_tensors, dim=dim)


# Unused helper classes removed to reduce LOC - keeping only core functions


# Utility functions for backward compatibility
def clear_all_pending_comms():
    _async_comm_manager.clear_pending()


def sync_all_comms():
    """Synchronize all pending communications."""  
    _async_comm_manager.clear_pending()
    sync_comm_stream()
