# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from typing import Any, Optional

import torch
from overrides import override
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.classification import MulticlassAccuracy, MulticlassJaccardIndex
from torchmetrics.clustering import NormalizedMutualInfoScore

# We need the functional backend to compute Accuracy from derived stat scores
from torchmetrics.functional.classification.accuracy import _accuracy_reduce

# We need the functional backend to compute IoU from a derived confusion matrix
from torchmetrics.functional.classification.jaccard import _jaccard_index_reduce


class IntervalNormalizedMutualInfoScore(NormalizedMutualInfoScore):
    """
    A variant of NormalizedMutualInfoScore that automatically computes and resets
    its state every N updates.

    This metric is useful for monitoring a clustering score during a training epoch
    without accumulating an entire epoch's worth of data in memory.

    Args:
        n_updates (int): The number of updates to accumulate before computing
                         the score and resetting.
        average_method (str): The method for normalization, passed to the parent.
                              Can be "min", "geometric", "arithmetic", or "max".
        **kwargs: Additional keyword arguments passed to the parent metric.
    """

    def __init__(self, n_updates: int = 100, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(n_updates, int) or n_updates <= 0:
            raise ValueError("Argument `n_updates` must be a positive integer.")
        self.n_updates = n_updates
        # Use add_state for the counter to ensure it's handled correctly by PyTorch Lightning
        self.add_state("updates_seen", default=torch.tensor(0), dist_reduce_fx="sum")

    @override(check_signature=False)
    def update(self, preds: Tensor, target: Tensor) -> Optional[Tensor]:
        """
        Updates the metric state. If n_updates is reached, it computes the NMI
        score, resets the state, and returns the score. Otherwise, it returns None.
        """
        # Add predictions and targets to the internal lists from the parent class
        super().update(preds, target)
        self.updates_seen += 1

    @property
    def score_ready(self) -> bool:
        """
        Returns True if the number of globally synced updates is greater than
        or equal to the configured interval.
        """
        # .item() is used to get the value from the tensor state
        return self.updates_seen.item() >= self.n_updates

    def get_score(self):  # Compute the score based on the accumulated data
        score = self.compute()
        # Manually reset the state to start the next interval
        self.reset()
        return score


class Entropy(Metric):
    """
    Computes the entropy of a probability distribution.

    The forward pass updates the metric's state for epoch-level tracking
    AND returns the stateless entropy of the current batch.
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, eps: float = 1e-9, **kwargs) -> None:
        super().__init__(**kwargs)
        self.eps = eps
        self.add_state("prob_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_points", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, probs: Tensor) -> None:
        """Updates the state with probabilities for epoch-level calculation."""
        if self.prob_sum.numel() == 1 and self.prob_sum.item() == 0.0:
            self.prob_sum = torch.zeros(
                probs.shape[1], device=self.device, dtype=self.dtype
            )
        self.prob_sum += torch.sum(probs, dim=0)
        self.total_points += probs.shape[0]

    def compute(self) -> Tensor:
        """Computes the entropy over the accumulated state for the entire epoch."""
        if self.total_points == 0:
            return torch.tensor(0.0, device=self.device)
        avg_probs = self.prob_sum / self.total_points
        return -torch.sum(avg_probs * torch.log2(avg_probs + self.eps))

    # ✨ OVERRIDE FORWARD TO HANDLE BOTH STEP AND EPOCH LOGIC ✨
    def forward(self, probs: Tensor) -> Tensor:
        """
        1. Updates the internal state for the epoch-level metric.
        2. Returns the stateless entropy for the current batch.
        """
        # Action 1: Update state for the epoch-level calculation
        self.update(probs)

        # Action 2: Compute and return the value for the current step
        if probs.numel() == 0:
            return torch.tensor(0.0, device=probs.device)
        avg_probs_batch = probs.mean(dim=0)
        return -torch.sum(avg_probs_batch * torch.log2(avg_probs_batch + self.eps))


class SlidingWindowNMI(NormalizedMutualInfoScore):
    """
        A variant of NormalizedMutualInfoScore that calculates the score based on a
        sliding window of the last N updates.

        This is useful for continuously monitoring a clustering score on recent data
        without unbounded memory growth. In a distributed setting, this maintains a
    -   window of N updates *per process*.

        Args:
            window_size (int): The number of recent updates to keep for computation.
            **kwargs: Additional keyword arguments passed to the parent metric.
    """

    def __init__(self, window_size: int = 100, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError("Argument `window_size` must be a positive integer.")
        self.window_size = window_size
        self.add_state("updates_seen", default=torch.tensor(0), dist_reduce_fx="sum")

    def forward(self, preds: Tensor, target: Tensor) -> None:
        """
        Updates the state with new predictions and targets. If the number of
        updates exceeds `window_size`, the oldest update is discarded.
        """
        # Add predictions and targets to the internal lists from the parent class
        super().forward(preds, target)
        self.updates_seen += 1

        # Enforce the sliding window by removing the oldest entry if full.
        # This is more memory-efficient than list slicing (e.g., self.preds[1:]).
        if len(self.preds) > self.window_size:
            self.preds.pop(0)
            self.target.pop(0)

    @property
    def score_ready(self) -> bool:
        """
        Returns True if the number of globally synced updates is greater than
        or equal to the configured interval.
        """
        # .item() is used to get the value from the tensor state
        return self.updates_seen.item() >= self.window_size

    def get_score(self):  # Compute the score based on the accumulated data
        score = self.compute()
        # Manually reset the state to start the next interval
        default = self._defaults["updates_seen"]
        self.updates_seen = default.detach().clone().to(self.updates_seen.device)
        return score


class DistanceMetric(Metric):
    """
    Abstract base class for calculating metrics with efficient, automatically
    generated distance buckets.

    This class provides the core logic for:
    1.  Creating disjoint ("between") distance buckets.
    2.  Defining derived, cumulative buckets ("below" and "above").
    3.  Efficiently updating only the disjoint buckets on each batch.
    4.  Orchestrating the final computation by aggregating the states of the
        disjoint buckets to calculate overall and derived metrics.

    Subclasses must implement the abstract methods to provide metric-specific
    logic for state handling and calculation.
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(
        self,
        metric_class: type[Metric],
        class_name_map: dict[int, str],
        max_distance: float,
        interval: float,
        mean_key: str,
        per_class_key: str,
        include_below: bool = True,
        include_above: bool = True,
        ignore_index: Optional[int] = -1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.class_name_map = class_name_map
        # Filter out negative keys like -1 which might be used for ignore_index
        self.num_classes = len(
            {k: v for k, v in class_name_map.items() if int(k) != ignore_index}
        )
        self.ignore_index = ignore_index
        self.mean_key = mean_key
        self.per_class_key = per_class_key

        self._disjoint_buckets, self._derived_buckets = self._create_buckets(
            max_distance, interval, include_below, include_above
        )

        self.metrics = torch.nn.ModuleDict()
        for key in self._disjoint_buckets:
            self.metrics[key] = metric_class(
                num_classes=self.num_classes,
                average="none",
                ignore_index=self.ignore_index,
            )

    def _get_base_state(self, metric: Metric) -> Any:
        """Abstract method to extract the state from a base metric."""
        raise NotImplementedError

    def _aggregate_states(self, states: list[Any]) -> Any:
        """Abstract method to sum the states from multiple base metrics."""
        raise NotImplementedError

    def _reduce_from_state(self, state: Any) -> tuple[Tensor, Tensor]:
        """Abstract method to compute per-class and mean metrics from a state."""
        raise NotImplementedError

    def _create_buckets(self, max_d, interval, include_below, include_above):
        """Generates definitions for disjoint and derived buckets."""
        disjoint_buckets = {}
        derived_buckets = {}
        steps = torch.arange(0, max_d, interval).tolist()

        # --- Disjoint bucket creation ---
        for i in range(len(steps)):
            start, end = steps[i], steps[i] + interval
            disjoint_buckets[f"between_{start:.0f}_to_{end:.0f}"] = (start, end)
        disjoint_buckets[f"between_{max_d:.0f}_to_inf"] = (max_d, float("inf"))

        base_keys = list(disjoint_buckets.keys())

        # --- Derived "below" buckets ---
        if include_below:
            # Start from 1 to ensure the first "below" bucket aggregates at least two base buckets
            for i in range(1, len(steps)):
                # The threshold is the upper bound of the range
                threshold = steps[i] + interval
                key = f"below_{threshold:.0f}"
                derived_buckets[key] = base_keys[: i + 1]

        # --- Derived "above" buckets ---
        if include_above:
            # Start from 1 to avoid an "above_0" bucket, which is the same as "overall"
            for i in range(1, len(steps)):
                # The threshold is the lower bound of the range
                threshold = steps[i]
                key = f"above_{threshold:.0f}"
                derived_buckets[key] = base_keys[i:]

        return disjoint_buckets, derived_buckets

    def update(self, preds: Tensor, target: Tensor, distance: Tensor) -> None:
        """Update the state of the metric for the disjoint buckets."""
        if preds.ndim == target.ndim + 1:
            preds = torch.argmax(preds, dim=1)
        if not (preds.shape == target.shape == distance.shape):
            raise ValueError(
                "preds, target, and distance tensors must have the same shape."
                f" Got shapes: preds={preds.shape}, target={target.shape}, distance={distance.shape}"
            )

        preds_flat, target_flat, distance_flat = (
            preds.flatten(),
            target.flatten(),
            distance.flatten(),
        )

        for key, (min_dist, max_dist) in self._disjoint_buckets.items():
            mask = (distance_flat >= min_dist) & (distance_flat < max_dist)
            if torch.any(mask):
                self.metrics[key].update(preds_flat[mask], target_flat[mask])

    def _format_output(
        self, mean_metric: Tensor, per_class_metric: Tensor
    ) -> dict[str, Any]:
        """Formats the raw tensor output into a clean dictionary with class names."""
        # Create a list of class names, handling potential ignore_index
        class_names = [self.class_name_map[str(i)] for i in range(self.num_classes)]

        # Map per-class scores to their names
        per_class_scores = {
            name: score.item() for name, score in zip(class_names, per_class_metric)
        }

        return {
            self.mean_key: mean_metric.item(),
            self.per_class_key: per_class_scores,
        }

    def compute(self) -> dict[str, Any]:
        """Compute final metrics by aggregating states from the disjoint buckets."""
        results = {}
        base_states = {
            key: self._get_base_state(metric) for key, metric in self.metrics.items()
        }

        # 1. Compute for disjoint buckets
        results["disjoint"] = {}
        for key, state in base_states.items():
            mean_metric, per_class_metric = self._reduce_from_state(state)
            results["disjoint"][key] = self._format_output(
                mean_metric, per_class_metric
            )

        # 2. Compute overall metric by aggregating all base states
        overall_state = self._aggregate_states(list(base_states.values()))
        mean_metric, per_class_metric = self._reduce_from_state(overall_state)
        results["overall"] = self._format_output(mean_metric, per_class_metric)

        # 3. Compute derived buckets
        for key, base_keys in self._derived_buckets.items():
            if not base_keys:
                continue
            derived_state = self._aggregate_states([base_states[k] for k in base_keys])
            mean_metric, per_class_metric = self._reduce_from_state(derived_state)

            bucket_type = key.split("_")[0]
            if bucket_type not in results:
                results[bucket_type] = {}
            results[bucket_type][key] = self._format_output(
                mean_metric, per_class_metric
            )

        return results

    def reset(self) -> None:
        """Resets all underlying metrics."""
        for metric in self.metrics.values():
            metric.reset()


class DistanceJaccardIndex(DistanceMetric):
    """Calculates Jaccard Index (IoU) with distance buckets."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            metric_class=MulticlassJaccardIndex,
            mean_key="mean",
            per_class_key="per_class",
            **kwargs,
        )

    def _get_base_state(self, metric: MulticlassJaccardIndex) -> Tensor:
        return metric.confmat

    def _aggregate_states(self, states: list[Tensor]) -> Tensor:
        return torch.stack(states).sum(dim=0)

    def _reduce_from_state(self, state: Tensor) -> tuple[Tensor, Tensor]:
        iou_per_class = _jaccard_index_reduce(
            state, average="none", ignore_index=self.ignore_index
        )
        miou = torch.nanmean(iou_per_class)
        return miou, iou_per_class


class DistanceAccuracy(DistanceMetric):
    """Calculates Multiclass Accuracy with distance buckets."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            metric_class=MulticlassAccuracy,
            mean_key="mean",
            per_class_key="per_class",
            **kwargs,
        )

    def _get_base_state(
        self, metric: MulticlassAccuracy
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return metric._final_state()

    def _aggregate_states(self, states: list[tuple[Tensor, ...]]) -> tuple[Tensor, ...]:
        # states is a list of (tp, fp, tn, fn) tuples
        summed_tp = torch.stack([s[0] for s in states]).sum(dim=0)
        summed_fp = torch.stack([s[1] for s in states]).sum(dim=0)
        summed_tn = torch.stack([s[2] for s in states]).sum(dim=0)
        summed_fn = torch.stack([s[3] for s in states]).sum(dim=0)
        return (summed_tp, summed_fp, summed_tn, summed_fn)

    def _reduce_from_state(self, state: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        tp, fp, tn, fn = state
        acc_per_class = _accuracy_reduce(tp, fp, tn, fn, average="none")
        mean_acc = torch.nanmean(acc_per_class)
        return mean_acc, acc_per_class
