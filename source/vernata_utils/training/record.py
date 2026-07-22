# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from torch import nn


class Branch:
    """
    A branch in the hierarchical recording tree.

    Each branch can have:
      - subbranches (further hierarchical categorization)
      - entries (the actual stored data)

    Attributes:
        name: The name of this branch (e.g. 'branchb')
        entries: A dict mapping unique entry names to their stored data.
        subbranches: A dict mapping a subbranch name to a Branch instance.
    """

    def __init__(self, name: Optional[str] = None) -> None:
        self.name: Optional[str] = name
        self.entries: dict[str, Any] = {}
        self.subbranches: dict[str, Branch] = {}

    def record(self, entry_name: str, info: Any) -> None:
        """
        Record an entry in this branch.

        Args:
            entry_name: The unique name for the entry.
            info: The data to store.

        Raises:
            ValueError: If an entry with the same name already exists.
        """
        if entry_name in self.entries:
            raise ValueError(
                f"Entry with name '{entry_name}' already exists in branch '{self.name}'."
            )
        self.entries[entry_name] = info

    def get_full_branches(self, path: Optional[list[str]] = None) -> list[str]:
        """
        Recursively collects the full branch paths that have at least one entry.
        Only branches that actually store entries are returned.

        Args:
            path: A list representing the path from the root to the current branch.

        Returns:
            A list of dot-separated full branch paths.
        """
        if path is None:
            path = []
        full_path = path + ([self.name] if self.name is not None else [])
        collected: list[str] = []
        # Only add branch if it has entries and is not the root (i.e. has a name)
        if self.entries and self.name is not None:
            collected.append(".".join(full_path))
        # Recursively check subbranches
        for sub in self.subbranches.values():
            collected.extend(sub.get_full_branches(full_path))
        return collected

    def get_subbranch(self, name: str) -> Branch:
        """
        Get or create a subbranch with the given name.

        Args:
            name: The name of the subbranch.

        Returns:
            The Branch corresponding to the name.
        """
        if name not in self.subbranches:
            self.subbranches[name] = Branch(name)
        return self.subbranches[name]

    def get_entry(self, entry_name: str) -> Any:
        """
        Retrieve an entry stored in this branch.

        Args:
            entry_name: The name of the entry to retrieve.

        Raises:
            KeyError: If the entry is not found.
        """
        if entry_name not in self.entries:
            raise KeyError(f"Entry '{entry_name}' not found in branch '{self.name}'.")
        return self.entries[entry_name]

    def __repr__(self) -> str:
        return f"Branch(name={self.name!r}, entries={list(self.entries.keys())}, subbranches={list(self.subbranches.keys())})"


class Record:
    """
    A hierarchical recorder that stores information (e.g. loss tensors or other data)
    in a tree-like structure. Categories are defined by a dot-separated string,
    and each category (branch) can have multiple uniquely named entries.

    Example:
        To record an entry in category 'brancha.branchb', you call:
            recorder.record(info, categories="brancha.branchb", name="item")

    Full branches are those branches that directly hold at least one entry.
    Attempting to record an entry with the same name in the same branch will raise a ValueError.
    """

    def __init__(self) -> None:
        # Use a root branch with no name.
        self.root = Branch()

    def record(self, info: Any, categories: str, name: str) -> None:
        """
        Record a piece of information under a hierarchical category.

        Args:
            info: The data to store (e.g. a loss tensor).
            categories: A dot-separated string representing the category hierarchy
                        (e.g. "brancha.branchb").
            name: A unique name for this piece of information in that branch.

        Raises:
            ValueError: If an entry with the same name already exists in the target branch.
        """
        # Split the dot-separated categories and traverse (or create) the branch tree.
        parts = categories.split(".")
        branch = self.root
        for part in parts:
            branch = branch.get_subbranch(part)
        # At this point, branch represents the full branch (leaf) for the given categories.
        branch.record(name, info)

    @property
    def categories(self) -> list[str]:
        """
        Get a list of all full branch paths that have at least one recorded entry.
        For example, if you have recorded entries under:
          "brancha.branchb" and "brancha.branchc"
        then the property returns:
          ['brancha.branchb', 'brancha.branchc']
        and does not return 'brancha' if it only serves as an intermediate node.

        Returns:
            list[str]: Full branch names with at least one entry.
        """
        return self.root.get_full_branches()

    def get(self, categories: str, name: str | None = None) -> Any | dict[Any]:
        """
        Retrieve a recorded entry by its full category and unique name.

        Args:
            categories: The dot-separated category string.
            name: The unique name of the entry.

        Returns:
            The recorded information.

        Raises:
            KeyError: If the specified branch or entry does not exist.
        """
        parts = categories.split(".")
        branch = self.root
        for part in parts:
            if part not in branch.subbranches:
                raise KeyError(
                    f"Branch '{part}' does not exist in the path '{categories}'."
                )
            branch = branch.subbranches[part]
        if name is None:
            return branch.entries
        else:
            return branch.get_entry(name)

    def __repr__(self) -> str:
        return f"InfoRecorder({self.root})"


@dataclass
class LossRecordEntry:
    loss: nn.Module
    per_dataset: bool
    log_kwargs: dict = field(default_factory=dict)


# Example usage:
if __name__ == "__main__":
    recorder = Record()

    # Imagine some loss tensors or other data:
    loss1 = 0.5  # placeholder for a tensor
    loss2 = 0.3  # placeholder for another tensor

    # Record an entry under the hierarchical category "brancha.branchb"
    recorder.record(info=loss1, categories="brancha.branchb", name="mse_loss")

    # Record another entry under "brancha.branchc"
    recorder.record(info=loss2, categories="brancha.branchc", name="l1_loss")

    # Print full branch categories that hold entries:
    print("Full branches with entries:", recorder.categories)

    # Retrieve a specific entry:
    print("MSE Loss:", recorder.get("brancha.branchb", "mse_loss"))
