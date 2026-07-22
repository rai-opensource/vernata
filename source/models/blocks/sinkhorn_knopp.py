# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from abc import ABC

import torch
import torch.distributed as dist
import torch.nn as nn
from overrides import override
from torch import Tensor
from vernata_utils.core import get_logger

logger = get_logger(__file__)


class _SinkhornKnoppNaive(nn.Module):
    """A DDP-safe Sinkhorn-Knopp layer for computing soft assignments.

    This module encapsulates the logic for the Sinkhorn-Knopp algorithm, which is
    used to compute soft assignment targets from a tensor of similarity scores.
    The module is designed to be fully compatible with Distributed Data Parallel (DDP)
    training and is mode-aware:

    - In `train()` mode: It performs a distributed version of the Sinkhorn-Knopp
      algorithm. It uses cross-GPU communication (`all_reduce`, `all_gather`) to
      ensure that the equipartition constraint (i.e., that each prototype is
      selected an equal number of times) is enforced over the entire global batch,
      rather than just the local per-GPU batch.

    - In `eval()` mode: It performs a standard, local version of the algorithm on
      the scores from the local batch only. This makes validation deterministic
      and free of distributed side effects.

    The key difference from a standard implementation is the handling of batch
    statistics (`N_total`) and the sums for normalization (`sum_Q_local`,
    `sum_row_Q`) in a DDP-aware manner during training.
    """

    def __init__(self, num_prototypes: int = 0):
        super().__init__()
        self.num_prototypes = num_prototypes

    def _get_world_size(self) -> int:
        """Safely gets the DDP world size.

        Returns:
            int: The world size if DDP is initialized, otherwise 1.
        """
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    def forward(
        self, similarity_scores: Tensor, temp: float, num_iter: int = 3
    ) -> Tensor:
        """Computes Sinkhorn-Knopp assignments for the given batch of scores.

        This is the main entry point for the module. It directly calls the
        assignment computation function, which adapts its behavior based on
        whether the module is in `train` or `eval` mode.

        Args:
            similarity_scores (Tensor): Raw similarity scores (e.g., dot products)
                between `N` samples and `K` prototypes. Shape: `(N, K)`.
            temp (float): The temperature parameter for sharpening the distribution.
                A smaller value leads to harder assignments.
            num_iter (int, optional): The number of Sinkhorn-Knopp iterations.
                Defaults to 3.

        Returns:
            Tensor: A tensor of soft assignment targets of shape `(N, K)`. Each
                row is a probability distribution and sums to 1.
        """
        return self._compute_assignments(similarity_scores, temp, num_iter)

    def _compute_assignments(
        self, scores: Tensor, temp: float, num_iter: int
    ) -> Tensor:
        """The core distributed or local Sinkhorn-Knopp algorithm.

        This method performs the iterative normalization process. In training mode,
        it uses `all_reduce` and `all_gather` to ensure the normalization is
        consistent with the global batch statistics across all GPUs. In evaluation
        mode, it performs a standard local computation.

        Args:
            scores (Tensor): The input similarity scores. Shape: `(N, K)`.
            temp (float): The temperature parameter.
            num_iter (int): The number of iterations.

        Returns:
            Tensor: The computed soft assignments. Shape: `(N, K)`.
        """
        world_size = self._get_world_size()

        # Step 1: Initialize the transport matrix Q.
        # We apply temperature scaling, exponentiate, and transpose to (K, N)
        # for convenient row/column sum operations.
        Q = torch.exp(scores / temp).t()
        N_local = Q.shape[1]  # Number of samples on this GPU
        K = Q.shape[0]  # Number of prototypes

        # Step 2: Determine the total number of samples (N_total) across all GPUs.
        # In eval mode or single-GPU training, this is just the local number of samples.
        if self.training and world_size > 1:
            # In distributed training, gather the number of samples from each GPU.
            local_n_tensor = torch.tensor([N_local], device=Q.device, dtype=torch.long)
            gathered_n_list = [
                torch.zeros_like(local_n_tensor) for _ in range(world_size)
            ]
            dist.all_gather(gathered_n_list, local_n_tensor)
            N_total = sum(t.item() for t in gathered_n_list)
        else:
            N_total = N_local

        # Early exit if there are no samples to process.
        if N_total == 0:
            return torch.empty(0, K, device=Q.device, dtype=Q.dtype)

        # Step 3: Initial global normalization.
        # Make the entire matrix sum to 1 across all GPUs.
        eps = 1e-6 if scores.dtype == torch.float16 else 1e-12
        sum_Q_local = Q.sum()
        if self.training and world_size > 1:
            dist.all_reduce(sum_Q_local)  # Sums `sum_Q_local` from all processes.
        Q /= sum_Q_local + eps

        # Step 4: Iterative Sinkhorn-Knopp normalization loop.
        for _ in range(num_iter):
            # --- Row Normalization (Equipartition Constraint) ---
            # Goal: Make each prototype (row) be selected an equal number of times globally.
            # This means each row should sum to 1/K of the total probability mass.
            sum_row_Q = torch.sum(Q, dim=1, keepdim=True)
            if self.training and world_size > 1:
                dist.all_reduce(sum_row_Q)
            Q /= sum_row_Q + eps
            Q /= K

            # --- Column Normalization (Assignment Constraint) ---
            # Goal: Ensure assignments for each sample are valid. Each column
            # should sum to 1/N_total of the total probability mass.
            # This is a local operation, scaled by the global total `N_total`.
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= N_total

        # Step 5: Final rescaling.
        # After the loop, each column sums to 1/N_total. We rescale so that each
        # column sums to 1, making it a valid probability distribution for each sample.
        Q *= N_total

        # Transpose back to the original (N, K) shape and return.
        return Q.t()


class _SinkhornKnoppWithMemoryBank(nn.Module):
    """A DDP-safe Sinkhorn-Knopp layer with a memory bank (queue).

    This module encapsulates the logic for the Sinkhorn-Knopp algorithm, which is
    used to compute soft assignment targets from similarity scores. It enhances
    the standard algorithm by using a local memory bank (queue) of past similarity
    scores. This stabilizes the assignments by enforcing the equipartition
    constraint over a much larger, more diverse set of samples than a single batch.
    The local memory bank is not synced across GPUs, only the local statistics.

    The module is designed to be fully compatible with Distributed Data Parallel (DDP)
    training and is mode-aware:

    - In `train()` mode: It performs a distributed version of the Sinkhorn-Knopp
      algorithm, leveraging cross-GPU communication (`all_reduce`, `all_gather`)
      to ensure computations are globally consistent. It also updates its internal
      queue by gathering scores from all GPUs, ensuring the queue is identical
      across all processes.

    - In `eval()` mode: It performs a local, non-distributed version of the
      algorithm. It still uses the queue (populated during training) to compute
      stable assignments but does NOT update it. This makes validation
      deterministic and free of side effects.

    Args:
        queue_size (int): The number of samples (similarity score vectors) to store
            in the memory bank.
        num_prototypes (int): The number of prototypes (K), which defines the
            dimension of the assignment space (i.e., the second dimension of the
            similarity scores tensor).
        dtype (torch.dtype, optional): The data type for the queue buffer.
            Defaults to torch.float32.

    Attributes:
        queue (torch.Tensor): The memory bank tensor of shape `(queue_size, num_prototypes)`.
            Stored as a buffer, so it's part of the module's state.
        queue_ptr (torch.Tensor): A single-element tensor acting as a pointer
            to the current position in the circular queue. Also a buffer.
        is_ready (torch.Tensor): A boolean tensor flag indicating if the queue has
            been filled enough to be used in computations. Also a buffer.
    """

    def __init__(
        self, queue_size: int, num_prototypes: int, dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        self.queue_size = queue_size
        self.num_prototypes = num_prototypes

        self.register_buffer(
            "_queue",
            torch.zeros(queue_size, num_prototypes, dtype=dtype),
            persistent=False,
        )
        self.register_buffer("_queue_ptr", torch.zeros(1, dtype=torch.long))
        self.queue_filled = False

    def _get_world_size(self) -> int:
        """Safely gets the DDP world size.

        Returns:
            int: The world size if DDP is initialized, otherwise 1.
        """
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
        return 1

    @property
    def current_queue_size(self) -> Tensor:
        """The current position pointer in the circular queue.

        Returns:
            Tensor: A single-element tensor indicating the current position
                in the queue for the next enqueue operation.
        """
        if self.queue_filled:
            return self._queue.size(0)
        else:
            return self._queue_ptr

    @property
    def current_queue(self) -> Tensor:
        """The memory bank tensor.

        Returns:
            Tensor: The queue tensor of shape `(queue_size, num_prototypes)`.
        """
        # If the queue isn't fully filled yet, we return only the valid portion
        # at the start. If the queue was filled at least once, we return the full buffer.
        current_queue_size = self.current_queue_size
        current_queue = self._queue[:current_queue_size, :]
        return current_queue

    @torch.no_grad()
    def _update_queue(self, new_scores: Tensor):
        """Updates the queue with new scores from the current batch.

        Note:
            This method is only called during training.

        Args:
            new_scores (Tensor): A tensor of new similarity scores from the local
                batch, with shape `(local_batch_size, num_prototypes)`.
        """
        if new_scores.shape[0] == 0:
            return

        # This implements a circular buffer.
        num_to_enqueue = new_scores.shape[0]
        ptr = int(self._queue_ptr[0])

        if ptr + num_to_enqueue > self.queue_size:
            # If the new scores would overflow the queue, wrap around.
            # First, fill the remaining space at the end of the queue.
            remainder = self.queue_size - ptr
            self._queue[ptr:] = new_scores[:remainder]
            # Then, fill the beginning of the queue with the rest of the scores.
            self._queue[: num_to_enqueue - remainder] = new_scores[remainder:]
            # Update the pointer to its new position after the wrap-around.
            self._queue_ptr[0] = num_to_enqueue - remainder
            if not self.queue_filled:
                self.queue_filled = True
        else:
            # If there's enough space, just add the scores and update the pointer.
            self._queue[ptr : ptr + num_to_enqueue] = new_scores
            self._queue_ptr[0] = ptr + num_to_enqueue
            # If the pointer reaches the end exactly, the queue is now full.
            if self._queue_ptr[0] == self.queue_size:
                self.queue_filled = True
                self._queue_ptr[0] = 0

    def forward(
        self, similarity_scores: Tensor, temp: float, num_iter: int = 3
    ) -> Tensor:
        """Computes Sinkhorn-Knopp assignments, using the queue if ready.

        This is the main entry point for the module. It orchestrates the process of
        computing assignments and updating the internal queue based on the current
        mode (`train` or `eval`).

        Args:
            similarity_scores (Tensor): Raw similarity scores (e.g., dot products)
                between `N` samples and `K` prototypes. Shape: `(N, K)`.
            temp (float): The temperature parameter for sharpening the distribution.
                A smaller value leads to harder assignments.
            num_iter (int, optional): The number of Sinkhorn-Knopp iterations.
                Defaults to 3.

        Returns:
            Tensor: A tensor of soft assignment targets of shape `(N, K)`. Each
                row is a probability distribution and sums to 1.
        """
        local_batch_size = similarity_scores.shape[0]

        # Step 1: Decide which scores to use for the Sinkhorn computation.
        # We concatenate the entries in the queue with the current batch's scores.
        scores_for_sk = torch.cat([similarity_scores, self.current_queue], dim=0)

        # Step 2: Perform the core Sinkhorn-Knopp computation.
        # This will be distributed in train mode and local in eval mode.
        assignments = self._compute_assignments(scores_for_sk, temp, num_iter)

        # Step 3: Slice the results. We only need the assignments corresponding
        # to the current batch's samples for the loss calculation.
        final_assignments = assignments[:local_batch_size, :]

        # Step 4: Conditionally update the queue.
        # This operation is only performed during training to avoid side effects
        # during validation and to keep the validation dataset out of the queue.
        if self.training:
            # We detach the scores from the computation graph before enqueuing
            # to prevent gradients from flowing back into the queue.
            self._update_queue(similarity_scores.detach())

        return final_assignments

    def _compute_assignments(
        self, scores: Tensor, temp: float, num_iter: int
    ) -> Tensor:
        """The core distributed or local Sinkhorn-Knopp algorithm.

        This method performs the iterative normalization process. In training mode,
        it uses `all_reduce` and `all_gather` to ensure the normalization is
        consistent with the global batch statistics across all GPUs. In evaluation
        mode, it performs a standard local computation.

        Args:
            scores (Tensor): The input similarity scores. Shape: `(N, K)`.
            temp (float): The temperature parameter.
            num_iter (int): The number of iterations.

        Returns:
            Tensor: The computed soft assignments. Shape: `(N, K)`.
        """
        world_size = self._get_world_size()

        # Step 1: Initialize the transport matrix Q.
        # We apply temperature scaling, exponentiate, and transpose to (K, N)
        # for convenient row/column sum operations.
        Q = torch.exp(scores / temp).t()
        N_local = Q.shape[1]  # Number of samples on this GPU
        K = Q.shape[0]  # Number of prototypes

        # Step 2: Determine the total number of samples (N_total) across all GPUs.
        # In eval mode or single-GPU training, this is just the local number of samples.
        if self.training and world_size > 1:
            # In distributed training, gather the number of samples from each GPU.
            local_n_tensor = torch.tensor([N_local], device=Q.device, dtype=torch.long)
            gathered_n_list = [
                torch.zeros_like(local_n_tensor) for _ in range(world_size)
            ]
            dist.all_gather(gathered_n_list, local_n_tensor)
            N_total = sum(t.item() for t in gathered_n_list)
        else:
            N_total = N_local

        # Early exit if there are no samples to process.
        if N_total == 0:
            return torch.empty(0, K, device=Q.device, dtype=Q.dtype)

        # Step 3: Initial global normalization.
        # Make the entire matrix sum to 1 across all GPUs.
        eps = 1e-6 if scores.dtype == torch.float16 else 1e-12
        sum_Q_local = Q.sum()
        if self.training and world_size > 1:
            dist.all_reduce(sum_Q_local)  # Sums `sum_Q_local` from all processes.
        Q /= sum_Q_local + eps

        # Step 4: Iterative Sinkhorn-Knopp normalization loop.
        for _ in range(num_iter):
            # --- Row Normalization (Equipartition Constraint) ---
            # Goal: Make each prototype (row) be selected an equal number of times globally.
            # This means each row should sum to 1/K of the total probability mass.
            sum_row_Q = torch.sum(Q, dim=1, keepdim=True)
            if self.training and world_size > 1:
                dist.all_reduce(sum_row_Q)
            Q /= sum_row_Q + eps
            Q /= K

            # --- Column Normalization (Assignment Constraint) ---
            # Goal: Ensure assignments for each sample are valid. Each column
            # should sum to 1/N_total of the total probability mass.
            # This is a local operation, scaled by the global total `N_total`.
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= N_total

        # Step 5: Final rescaling.
        # After the loop, each column sums to 1/N_total. We rescale so that each
        # column sums to 1, making it a valid probability distribution for each sample.
        Q *= N_total

        # Transpose back to the original (N, K) shape and return.
        return Q.t()


def SinkhornKnopp(
    queue_size: int, num_prototypes: int, dtype: torch.dtype = torch.float32
):
    """
    Factory function to create a Sinkhorn-Knopp layer, either with or without a queue.

    Args:
        queue_size (int): The size of the queue. If 0, the queue-less version is used.
        num_prototypes (int): Number of prototypes for the Sinkhorn-Knopp layer.
        dtype (torch.dtype, optional): The data type for the layer's computations.
            Defaults to torch.float32.

    Returns:
        An instance of either AlgorithmWithQueue or AlgorithmWithoutQueue.
    """
    if queue_size <= 0:
        # Otherwise, return an instance of the class that does not use a queue.
        return _SinkhornKnoppNaive(num_prototypes=num_prototypes)
    else:
        # If queue_size is positive, return an instance of the class that uses a queue.
        return _SinkhornKnoppWithMemoryBank(
            queue_size=queue_size, num_prototypes=num_prototypes, dtype=dtype
        )
