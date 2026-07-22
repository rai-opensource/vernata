# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import copy
import datetime
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Mapping

import hydra
import yaml
from omegaconf import DictConfig, ListConfig, Node, OmegaConf, open_dict
from omegaconf.basecontainer import BaseContainer


def to_dict(config: DictConfig) -> dict:
    return OmegaConf.to_container(config)


def current_time_resolver(format: str = "%Y-%m-%d__%H-%M-%S") -> str:
    return datetime.datetime.now().strftime(format)


def multiply_resolver(a: float, b: float) -> float:
    return a * b


def val_check_interval_resolver(
    val_check_interval_in_steps: int, accumulate_grad_batches: int
) -> int:
    """Computes the validation check interval in terms of number of batches.
    Trainer expects the argument as the number of batches, but we want to specify it
    in number of steps (parameter val_check_interval_in_steps).

    Args:
        val_check_interval (int): Number of steps between validation checks.
        accumulate_grad_batches (int):  Number of batches to accumulate gradients over.

    Returns:
        int: Number of batches between validation checks.
    """
    if val_check_interval_in_steps < 1:
        raise ValueError(
            f"val_check_interval_in_steps must be at least 1, got {val_check_interval_in_steps}."
        )
    if accumulate_grad_batches < 1:
        raise ValueError(
            f"accumulate_grad_batches must be at least 1, got {accumulate_grad_batches}."
        )

    val_check_interval_in_batches = int(
        val_check_interval_in_steps * accumulate_grad_batches
    )
    return val_check_interval_in_batches


def in_channels_resolver(feat_keys: list[str], known_lengths: dict[str, int]) -> int:
    """
    Returns the total number of channels in the input features.

    Parameters:
      feat_keys: List of feature keys to look up.
      known_lengths: Dictionary mapping feature keys to their lengths.

    Returns:
      The total number of channels.
    """
    if not isinstance(feat_keys, (list, ListConfig)):
        raise ValueError(
            f"feat_keys must be a list or ListConfig, got {type(feat_keys)}."
        )
    if not isinstance(known_lengths, (dict, DictConfig)):
        raise ValueError(
            f"known_lengths must be a dictionary, got {type(known_lengths)}."
        )
    if not all([key in known_lengths for key in feat_keys]):
        missing_keys = [key for key in feat_keys if key not in known_lengths]
        raise ValueError(
            f"Some keys in feat_keys are not present in known_lengths: {missing_keys}."
        )

    total_channels = sum(known_lengths.get(key) for key in feat_keys)
    return total_channels


def key_slice_resolver(
    key: str, feat_keys: list[str], known_lengths: dict[str, int]
) -> ListConfig[int, int]:
    """Generates the slice of the feature vector that is the colors

    Args:
        key (str): The key for which to find out the slice.
        feat_keys (list[str]): The keys of the features to consider.
        known_lengths (dict[str, int]): A dictionary mapping feature keys to their lengths.

    Returns:
        list[int, int]: A tuple containing the start and end indices of the slice for the given key.
    """
    if not isinstance(feat_keys, (list, ListConfig)):
        raise ValueError(
            f"feat_keys must be a list or ListConfig, got {type(feat_keys)}."
        )
    if not isinstance(known_lengths, (dict, DictConfig)):
        raise ValueError(
            f"known_lengths must be a dictionary, got {type(known_lengths)}."
        )
    if key not in feat_keys:
        warnings.warn(f"Key '{key}' not found in feat_keys. Setting to [0, 0].")
        return OmegaConf.create([0, 0])

    start = sum(known_lengths.get(k) for k in feat_keys[: feat_keys.index(key)])
    end = start + known_lengths.get(key)
    output = OmegaConf.create([start, end])
    return output


def length_from_slice_resolver(slice_obj: ListConfig) -> int:
    """Calculates the length represented by a slice object.

    Args:
        slice_obj (slice): The slice object to evaluate.

    Returns:
        int: The length of the slice.
    """
    if not isinstance(slice_obj, (list, ListConfig)) or len(slice_obj) != 2:
        raise ValueError(
            f"slice_obj must be a list or ListConfig of length 2, got {type(slice_obj)} with length {len(slice_obj)}."
        )
    start, stop = slice_obj
    length = stop - start
    return length


def dict_lookup_resolver(key_s, mapping):
    """
    Returns the value associated with `key` in `mapping`.

    Parameters:
      key_s: The key(s) to look up.
      mapping: A dictionary or a string representation of a dictionary.

    Returns:
      The value for the given key.
    """
    if not isinstance(mapping, (dict, DictConfig)):
        raise ValueError(
            f"Unable to parse mapping: {mapping}, must be dict, is {type(mapping)}."
        )
    if isinstance(key_s, (list, ListConfig)):
        output = {key: mapping.get(key) for key in key_s}
        output = OmegaConf.create(output)
    else:
        output = mapping.get(key_s)

    if isinstance(output, (DictConfig, ListConfig)):
        output._set_parent(mapping)

    return output


def map_list_via_dict_resolver(
    key_list: list[str], mapping: dict | DictConfig
) -> DictConfig:
    """Maps a list of keys to their corresponding values in a dictionary.

    Args:
        key_list (list[str]): List of keys to map by.
        mapping (dict | DictConfig): The dictionary to map from.

    Returns:
        DictConfig: A new DictConfig containing the mapped keys and their values.
    """
    if not isinstance(mapping, (dict, DictConfig)):
        raise ValueError(
            f"Unable to parse mapping: {mapping}, must be dict, is {type(mapping)}."
        )
    if not isinstance(key_list, (list, ListConfig)):
        raise ValueError(
            f"key_list must be a list or ListConfig, got {type(key_list)}."
        )

    filtered_dict = {key: mapping[key] for key in key_list if key in mapping}
    returned_list = OmegaConf.create(filtered_dict)
    return returned_list


def filter_list_via_map_resolver(
    key_list: ListConfig[str], mapping: DictConfig[str, bool]
) -> DictConfig:
    """Filters a dictionary based on a list of keys.

    Args:
        key_list (list[str]): List of keys to filter by.
        mapping (DictConfig[str, bool]): The dictionary to filter.

    Returns:
        DictConfig: A new DictConfig containing only the specified keys.
    """
    if not isinstance(mapping, (dict, DictConfig)):
        raise ValueError(
            f"Unable to parse mapping: {mapping}, must be dict, is {type(mapping)}."
        )
    if not isinstance(key_list, (list, ListConfig)):
        raise ValueError(
            f"key_list must be a list or ListConfig, got {type(key_list)}."
        )

    filtered_dict = [key for key in key_list if mapping[key]]
    returned_list = OmegaConf.create(filtered_dict)
    return returned_list


def eval_resolver(code: str) -> Any:
    """Evaluates the code provided

    Args:
        code (str): Code to execute

    Returns:
        Any: result of said code
    """
    result = eval(code)
    return result


def append_str_resolver(
    append_str: str, append_to: str | list | ListConfig
) -> str | ListConfig:
    if isinstance(append_to, str):
        output = f"{append_to}{append_str}"
    elif isinstance(append_to, (list, ListConfig)):
        output = [f"{append_str}{item}" for item in append_to]
        if isinstance(append_to, ListConfig):
            output = OmegaConf.create(output)
    return output


def in_resolver(item: str, list_: list | ListConfig):
    return item in list_


def flexible_resolver(dict_: dict, key: str, default: Any) -> Any:
    """Resolves a query based on the provided _registry_name_

    Args:
        dict_ (dict): Node in which _regsitry_name_ is specified.
        key (str): Key which to resolve based on _regsitry_name_.
        default (Any): Value if key not present.

    Returns:
        Any: Result of lookup.
    """
    names = dict_["_registry_name_"]
    if names is None:
        return None
    is_iterable = isinstance(names, (list, ListConfig))
    if not is_iterable:
        names = [names]

    values = {}
    for name in names:
        if name is None:
            continue
        specific_dict = dict_[name]
        value = specific_dict.get(key, default)
        values[name] = value
    values = OmegaConf.create(values)

    if not is_iterable:
        name = names[0]
        return values[name]
    else:
        return values


def proxy_resolver(dict_: dict, kwargs: dict = None) -> Node:
    """Copies the whole dict from another node, and overwrites with own kwargs.

    Args:
        dict_ (dict): Node to copy.
        kwargs (dict, optional): Dict of kwargs. Defaults to None.

    Returns:
        Node: Copied node.
    """
    kwargs = {} if kwargs is None else kwargs

    return_dict = copy.deepcopy(dict_)
    return_dict.update(kwargs)
    if not isinstance(return_dict, BaseContainer):
        return_dict_config = OmegaConf.create(return_dict)
    else:
        return_dict_config = return_dict
    return return_dict_config


def recursive_update_resolver(source: DictConfig, updates: DictConfig) -> Node:
    """Copies the whole dict from another node, and revursively overwrites with own dict.

    Args:
        dict_ (DictConfig): Node to copy.
        updates (DictConfig): Dict of updates.

    Returns:
        Node: Copied node.
    """
    for key in updates:
        value = updates[key]
        # Check if the key exists and if both the source and update values are dict-like
        if key in source:
            if isinstance(source.get(key), DictConfig) and isinstance(value, Mapping):
                # If so, recurse into the nested dictionary
                source[key] = recursive_update_resolver(source[key], value)
            else:
                # Otherwise, overwrite the value (handles lists, primitives, type changes)
                source[key] = value
        else:
            with open_dict(source):
                source[key] = value

    return source


def first_in_list_resolver(keys_in_order: list, must_be_in: list) -> Any:
    """Returns the first value in keys_in_order, that is also in must_be_in.

    Args:
        keys_in_order (list): List of values.
        must_be_in (list): List of accepted values.

    Returns:
        Any: As described.
    """
    for key in keys_in_order:
        if key in must_be_in:
            return key
    else:
        raise ValueError(
            f"None of the keys in {keys_in_order} were found in {must_be_in}."
        )


def split_before_symbol_resolver(input_string: str, symbol: str) -> str:
    """Takes the given input_string and returns anything before the first occurrence of the symbol.

    Args:
        input_string (str): To be split.
        symbol (str): Split symbol.

    Returns:
        str: Part of string before symbole (or whole if symbol not present).
    """
    if not isinstance(input_string, str):
        return input_string

    before = input_string.split(symbol)[0]
    return before


def class_summaries_resolver(
    class_summaries: DictConfig,
    class_name_map: DictConfig,
    class_color_map: DictConfig,
    undefined_key: str = "Undefined",
) -> DictConfig:
    """Processes class summary definitions into consolidated, re-indexed mappings.

    This function transforms high-level class groupings into a structured
    configuration. For each user-defined summary, it resolves class names to
    IDs, creates a new re-indexed class map, and generates a corresponding
    color map.

    **Crucially, it also automatically generates a "original" summary**, which
    represents the original, un-summarized `class_name_map` and `class_color_map`
    in the same standardized format.

    Args:
        class_summaries (DictConfig): A configuration defining the class groupings.
            The structure is `{summary_name: {top_class: [bottom_class_1, ...]}}`.
            Example:
                {'vehicles_summary': {'Vehicle': ['Car', 'Truck'], 'Person': ['Pedestrian']}}
        class_name_map (DictConfig): The original mapping from global class
            indices (as strings) to their names.
            Example:
                {'-1': 'Undefined', '0': 'Car', '1': 'Truck', '2': 'Pedestrian'}
        class_color_map (DictConfig): The original mapping from class indices
            (as strings) to their RGB colors.
            Example:
                {'0': [255, 0, 0], '1': [0, 255, 0], '2': [0, 0, 255]}
        undefined_key (str): The string identifier for the "undefined" class.

    Returns:
        DictConfig: A configuration where each key is a summary name, including
            the special "original" key. Each value is a dictionary containing the
            resolved `id_map`, the `class_map`, and the `color_map`.
            Example structure:
            {
                "original": {
                    "id_map": {"0": [0], "1": [1], "2": [2], ...},
                    "class_map": {"0": "Car", "1": "Truck", ...},
                    "color_map": {"0": [255, 0, 0], "1": [0, 255, 0], ...}
                },
                "vehicles_summary": { ... }
            }

    Raises:
        ValueError: If a class name in `class_summaries` is not found
            in `class_name_map`, or if a required color is missing from
            `class_color_map`.
    """
    try:
        name_to_index_map = {v: int(k) for k, v in class_name_map.items()}
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"Could not convert keys in class_name_map to integers. Error: {e}"
        )

    resolved_ids: dict[str, dict[str, list[int]]] = {}
    resolved_colors: dict[str, dict[str, list[int]]] = {}

    # Process user-defined summaries
    for summary_name, top_classes in class_summaries.items():
        resolved_ids[summary_name] = {}
        resolved_colors[summary_name] = {}
        for top_class_name, bottom_class_names in top_classes.items():
            numeric_indices = []
            for class_name in bottom_class_names:
                if class_name not in name_to_index_map:
                    raise ValueError(
                        f"Class name '{class_name}' from summary '{summary_name}' under '{top_class_name}' "
                        f"was not found in the class_name_map."
                    )
                numeric_indices.append(name_to_index_map[class_name])

            sorted_indices = sorted(numeric_indices)
            resolved_ids[summary_name][top_class_name] = sorted_indices

            if sorted_indices:
                primary_index_str = str(sorted_indices[0])
                if primary_index_str not in class_color_map:
                    raise ValueError(
                        f"Class index '{primary_index_str}' for top class '{top_class_name}' "
                        f"was not found in the class_color_map."
                    )
                resolved_colors[summary_name][top_class_name] = class_color_map[
                    primary_index_str
                ]

    summaries = {}
    for summary_name, summary_class_to_ids in resolved_ids.items():
        summary_class_to_color = resolved_colors[summary_name]
        summary_ids_to_ids = {}
        summary_class_map = {}
        summary_color_map = {}

        summary_classes = list(summary_class_to_ids.keys())
        undefined_exists = undefined_key in summary_classes
        if undefined_exists:
            summary_classes.remove(undefined_key)
            summary_ids_to_ids["-1"] = [-1]
            summary_class_map["-1"] = undefined_key
            summary_color_map["-1"] = summary_class_to_color[undefined_key]

        for i, class_name in enumerate(sorted(summary_classes)):
            summary_ids_to_ids[str(i)] = summary_class_to_ids[class_name]
            summary_class_map[str(i)] = class_name
            summary_color_map[str(i)] = summary_class_to_color[class_name]

        summary_dict = {
            "id_map": summary_ids_to_ids,
            "class_map": summary_class_map,
            "color_map": summary_color_map,
        }
        summaries[summary_name] = summary_dict

    # --- Add the base configuration ---
    # Create an id_map where each class maps to its own ID.
    base_id_map = {str(idx): [int(idx)] for idx, name in class_name_map.items()}
    summaries["original"] = {
        "id_map": base_id_map,
        "class_map": class_name_map,
        "color_map": class_color_map,
    }

    final_output_config = OmegaConf.create(summaries)
    return final_output_config


class ConfigurationError(Exception):
    pass


def remove_hidden_keys(cfg):
    """
    Recursively remove keys starting with '__' from the OmegaConf DictConfig,
    temporarily disabling struct mode to allow deletion.
    """
    if isinstance(cfg, DictConfig):
        # Temporarily disable struct mode to allow deletion
        OmegaConf.set_struct(cfg, False)
        # Iterate over a static list of keys to avoid modification issues
        for key in list(cfg.keys()):
            if key.startswith("__"):
                del cfg[key]
            else:
                remove_hidden_keys(cfg[key])
        # Re-enable struct mode if desired.
        OmegaConf.set_struct(cfg, True)
    elif isinstance(cfg, list):
        for item in cfg:
            remove_hidden_keys(item)
    return cfg


def maybe_register_new_resolver(name: str, resolver: Callable):
    if not OmegaConf.has_resolver(name):
        OmegaConf.register_new_resolver(name, resolver)


def concatenate_nodes_resolver(config_nodes: list[dict]):
    all_concatenated = {}
    for config_node in config_nodes:
        if config_node is None:
            continue
        registry_category = config_node["_registry_category_"]
        registry_name_s = config_node["_registry_name_"]
        if registry_name_s is None:
            continue
        elif isinstance(registry_name_s, (list, ListConfig)):
            registry_names = registry_name_s
        else:
            registry_names = [registry_name_s]

        all_concatenated[registry_category] = registry_names

    all_concatenated = OmegaConf.create(all_concatenated)
    return all_concatenated


def make_dict_wandb_safe(item: Any) -> dict:
    """Recursively converts empty dictionaries and lists to strings.
    This is necessary because otherwise wandb prunes that key-value pair.

    Args:
        item (dict): The dictionary to stringify recursively.

    Returns:
        dict: The dictionary with empty dictionaries converted to strings.
    """
    if isinstance(item, dict):
        if len(item) == 0:
            return "{}"
        else:
            return {k: make_dict_wandb_safe(v) for k, v in item.items()}
    elif isinstance(item, list):
        if len(item) == 0:
            return "[]"
        else:
            return [make_dict_wandb_safe(v) for v in item]
    else:
        return item


def reconstruct_wandb_config(item: Any) -> Any:
    """Recursively converts placeholder strings back into empty dicts and lists.
    This is the reverse of make_dict_wandb_safe.

    Args:
        item (Any): The data structure to reconstruct.

    Returns:
        Any: The data structure with empty dicts and lists restored.
    """
    if isinstance(item, str):
        if item == "{}":
            return {}
        if item == "[]":
            return []
        return item
    elif isinstance(item, dict):
        return {k: reconstruct_wandb_config(v) for k, v in item.items()}
    elif isinstance(item, list):
        return [reconstruct_wandb_config(v) for v in item]
    else:
        return item


def tartanground_num_classes_resolver(class_map: DictConfig, ignore_index: int = -1):
    num_classes = len(class_map)
    if str(ignore_index) in class_map:
        num_classes -= 1
    return num_classes


def tartanground_class_map_resolver(
    class_map: DictConfig, undefined_key: str = "Undefined"
) -> DictConfig:
    actual_class_map = class_map["class_map"]
    keys = list(actual_class_map.keys())
    undefined_exists = undefined_key in keys
    if undefined_exists:
        keys.remove(undefined_key)

    class_name_map = {str(i): key for i, key in enumerate(keys)}

    if undefined_exists:
        class_name_map["-1"] = undefined_key

    class_name_map_sorted = {
        k: v for k, v in sorted(class_name_map.items(), key=lambda item: int(item[0]))
    }
    class_name_map_config = OmegaConf.create(class_name_map_sorted)
    return class_name_map_config


def tartanground_color_map_resolver(
    class_map: DictConfig, color_map: DictConfig
) -> DictConfig:
    """Maps string color map to numeric color map

    Args:
        class_map (DictConfig): Map from class id (str) to class name (str)
        color_map (DictConfig): Map from class name (str) to color (List[int])

    Returns:
        DictConfig: Map from class id (str) to color (List[int])
    """
    assert len(class_map) == len(color_map)

    class_name_to_id = {v: k for k, v in class_map.items()}

    class_id_to_color = {}
    for class_name, color in color_map.items():
        class_id = class_name_to_id[class_name]
        class_id_to_color[class_id] = color

    class_id_to_color_sorted = {
        k: v
        for k, v in sorted(class_id_to_color.items(), key=lambda item: int(item[0]))
    }
    class_id_to_color_config = OmegaConf.create(class_id_to_color_sorted)

    return class_id_to_color_config


def register_resolvers():
    maybe_register_new_resolver(name="current_time", resolver=current_time_resolver)
    maybe_register_new_resolver(name="multiply", resolver=multiply_resolver)
    maybe_register_new_resolver(
        name="val_check_interval_steps_to_batches",
        resolver=val_check_interval_resolver,
    )
    maybe_register_new_resolver(name="in_channels", resolver=in_channels_resolver)
    maybe_register_new_resolver(name="key_slice", resolver=key_slice_resolver)
    maybe_register_new_resolver(
        name="length_from_slice", resolver=length_from_slice_resolver
    )
    maybe_register_new_resolver(name="dict_lookup", resolver=dict_lookup_resolver)
    maybe_register_new_resolver(
        name="map_list_via_dict", resolver=map_list_via_dict_resolver
    )
    maybe_register_new_resolver(
        name="filter_list_via_map", resolver=filter_list_via_map_resolver
    )
    maybe_register_new_resolver(name="eval", resolver=eval_resolver)
    maybe_register_new_resolver(name="append_str", resolver=append_str_resolver)
    maybe_register_new_resolver(name="in", resolver=in_resolver)
    maybe_register_new_resolver(name="flexible_resolver", resolver=flexible_resolver)
    maybe_register_new_resolver(name="proxy", resolver=proxy_resolver)
    maybe_register_new_resolver(
        name="recursive_update", resolver=recursive_update_resolver
    )
    maybe_register_new_resolver(name="first_in_list", resolver=first_in_list_resolver)
    maybe_register_new_resolver(
        name="split_before_symbol", resolver=split_before_symbol_resolver
    )
    maybe_register_new_resolver(name="concatenate", resolver=concatenate_nodes_resolver)
    maybe_register_new_resolver(
        name="tartanground_num_classes", resolver=tartanground_num_classes_resolver
    )
    maybe_register_new_resolver(
        name="tartanground_class_map", resolver=tartanground_class_map_resolver
    )
    maybe_register_new_resolver(
        name="tartanground_color_map", resolver=tartanground_color_map_resolver
    )
    maybe_register_new_resolver(
        name="class_summaries", resolver=class_summaries_resolver
    )


class Config:
    def __init__(self, cfg: DictConfig | None = None):
        """
        A hierarchical configuration manager that behaves like OmegaConf but adds extra initialization steps.

        Args:
            cfg (omegaconf.DictConfig, optional): The DictConfig to instantiate from.
        """
        if type(cfg) == dict:
            cfg = OmegaConf.create(cfg)

        # Locate the project root directory
        project_root_dir = self.default_project_root_dir

        self._set_config(cfg=cfg, project_root_dir=project_root_dir)

        register_resolvers()

        self._check_for_configuration_errors()

    @property
    def default_project_root_dir(self) -> Path:
        project_root_dir = Path(__file__).resolve().parents[3]
        return project_root_dir

    def _set_config(self, cfg: DictConfig, **kwargs):
        # Store additional metadata
        OmegaConf.set_struct(cfg, False)
        for k, v in kwargs.items():
            cfg[k] = v
        OmegaConf.set_struct(cfg, True)
        self._config = cfg

    def reset(self) -> "Config":
        """
        Resets the configuration to an empty state.
        """
        # Create an empty OmegaConf DictConfig object to avoid type errors.
        # hydra.initialize(version_base=None, config_path="../../../resources/configs/")
        cfg = hydra.compose(config_name="config")
        project_root_dir = self.default_project_root_dir

        self._set_config(cfg=cfg, project_root_dir=project_root_dir)
        return self

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """
        Create a Config instance from a YAML file.

        Args:
            yaml_path (str): Path to the YAML configuration file.
        Returns:
            Config: The loaded configuration instance.
        """
        with open(yaml_path, "r") as f:
            cfg_dict = yaml.safe_load(f)
        cfg = OmegaConf.create(cfg_dict)

        config_instance = cls(cfg=cfg)
        return config_instance

    def reset_from_yaml(self, yaml_path: str) -> "Config":
        """
        Load configuration from a YAML file.

        Args:
            yaml_path (str): Path to the YAML configuration file.

        Returns:
            Config: The loaded configuration instance.
        """
        with open(yaml_path, "r") as f:
            cfg_dict = yaml.safe_load(f)
        cfg = OmegaConf.create(cfg_dict)

        self._set_config(cfg=cfg)
        return self

    def reset_from_dictconfig(self, cfg: DictConfig) -> "Config":
        """
        Load configuration from a DictConfig.

        Args:
            cfg (DictConfig): The DictConfig to load.

        Returns:
            Config: The loaded configuration instance.
        """
        self._set_config(cfg=cfg)
        return self

    def __getattr__(self, name):
        """Delegate attribute access to the underlying OmegaConf object if the attribute isn't a method in Config."""
        return getattr(self._config, name)

    def __setattr__(self, name, value):
        """Delegate attribute setting to the underlying OmegaConf object, unless it's a class attribute."""
        if name in {"_config", "timestamp", "project_root_dir"}:
            super().__setattr__(name, value)
        else:
            setattr(self._config, name, value)

    def __repr__(self):
        """Return the string representation of the underlying OmegaConf object."""
        return repr(self._config)

    def __getitem__(self, key):
        """Allow dictionary-style access."""
        return self._config[key]

    def __setitem__(self, key, value):
        """Allow dictionary-style setting."""
        self._config[key] = value

    def __contains__(self, item):
        return item in self._config

    def save(self, path):
        """Save the configuration to a YAML file."""
        OmegaConf.save(self._config, path)

    def get_config(self) -> DictConfig:
        """Return the underlying OmegaConf object."""
        return self._config

    def resolve(self) -> "Config":
        OmegaConf.resolve(self._config)
        self._config = remove_hidden_keys(self._config)
        return self

    @contextmanager
    def edit(self):
        """
        A context manager that temporarily disables OmegaConf's struct mode,
        allowing modifications to the configuration.

        Example:
        with config.edit():
            config["profiler"] = {"_registry_category_": "profiler", "_registry_name_": None}
        """

        # --- Context Manager Logic ---
        original_struct = self._config._get_flag("struct")
        original_readonly = self._config._get_flag("readonly")
        OmegaConf.set_struct(self._config, False)
        OmegaConf.set_readonly(self._config, False)
        try:
            yield self._config
        finally:
            OmegaConf.set_struct(self._config, original_struct)
            OmegaConf.set_readonly(self._config, original_readonly)

    def to_dict(self):
        """Return dict."""
        if not self.resolve:
            warnings.warn(
                "Config has not yet been resolved, converting to dict "
                "might leave unresolved dependencies! "
                "Call config.resolve() to remedy this problem."
            )
        dict_ = OmegaConf.to_container(self._config)
        return dict_

    def __repr__(self) -> str:
        """Pretty-print the configuration in a YAML-like format."""
        representation = yaml.dump(
            OmegaConf.to_container(self._config, resolve=True),
            default_flow_style=False,
            sort_keys=False,
            indent=4,
        )
        return representation

    def set_read_only(self, read_only: bool):
        return OmegaConf.set_readonly(self._config, read_only)

    def get(self, key: str, default_value):
        return self._config.get(key, default_value=default_value)

    def _check_for_configuration_errors(self):
        if (
            "orchestrate" not in self._config
            or "stages" not in self._config.orchestrate
        ):
            raise ConfigurationError(
                "orchestrate.stages is missing from the configuration."
            )
        stages = self._config.orchestrate.stages

        if stages is None or len(stages) < 1:
            raise ConfigurationError(
                "orchestrate.stages must have at least one entry, but none were found."
            )
        if len(stages) > 1:
            raise ConfigurationError(
                f"orchestrate.stages has {len(stages)} entries, but more than one stage is currently not supported / tested."
            )

    def update(self, update_dict: dict) -> "Config":
        """
        Recursively updates the configuration with values from a dictionary.

        This method merges the `update_dict` into the existing config following
        specific rules decided upon:
        - Dictionaries are merged recursively, preserving existing keys.
        - All other types (lists, primitives, etc.) in the update_dict will
          completely overwrite the corresponding values in the original config.
        - A `None` value in the update dictionary will set the config value to `None`.

        Args:
            update_dict (dict): The dictionary containing values to update.
            edit_force (bool): Whether to force in edit().

        Returns:
            Config: The current instance to allow for method chaining.
        """
        with self.edit():
            self._recursive_update(self._config, update_dict)
        return self

    def _recursive_update(self, source: DictConfig | ListConfig, updates: dict):
        for key, value in updates.items():
            # ----------------------------------------------------------------
            # 1. HANDLE SOURCE BEING A LIST (Key "0" -> Index 0)
            # ----------------------------------------------------------------
            if isinstance(source, (ListConfig, list)):
                try:
                    actual_key = int(key)
                except ValueError:
                    continue  # Cannot access list with non-int key

                if actual_key < 0 or actual_key >= len(source):
                    # Optional: Handle appending if needed, otherwise skip
                    continue
            else:
                # Source is a Dict/DictConfig
                actual_key = key

            # ----------------------------------------------------------------
            # 2. CHECK IF WE SHOULD RECURSE
            # ----------------------------------------------------------------
            should_recurse = False
            target_exists = False

            # First check if the target key/index exists in the node
            if isinstance(source, (dict, DictConfig)):
                target_exists = actual_key in source
            elif isinstance(source, (list, ListConfig)):
                target_exists = 0 <= actual_key < len(source)

            if target_exists and isinstance(value, Mapping):
                # CRITICAL FIX: Distinguish between OmegaConf objects and raw dicts
                if isinstance(source, (DictConfig, ListConfig)):
                    # Get the node WITHOUT resolving interpolations
                    node = source._get_node(actual_key)

                    # We only recurse if the UNRESOLVED node is a Container (Dict/List).
                    # If 'node' is an Interpolation (ValueNode), isinstance(..., DictConfig)
                    # will be False, and we will fall through to overwrite.
                    if isinstance(node, (DictConfig, ListConfig)):
                        should_recurse = True
                    else:
                        raise ConfigurationError(
                            f"You're trying to update a reference with a dict! Key: {actual_key},  Prior: {node._value()}, New: {value}. Please update the underlying value instead."
                        )
                else:
                    # For standard python dicts/lists, standard isinstance works
                    if isinstance(source[actual_key], (dict, list)):
                        should_recurse = True

            # ----------------------------------------------------------------
            # 3. EXECUTE UPDATE
            # ----------------------------------------------------------------
            if should_recurse:
                self._recursive_update(source[actual_key], value)
            else:
                source[actual_key] = value

    def get_wandb_safe_dict(self) -> dict:
        wandb_safe_config = copy.deepcopy(self.to_dict())
        wandb_safe_config = make_dict_wandb_safe(wandb_safe_config)
        return wandb_safe_config

    def reset_from_dict(self, dictionary: dict):
        cfg = OmegaConf.create(dictionary)
        self._set_config(cfg=cfg)
        return self

    def reset_from_wandb(self, yaml_path: str):
        with open(yaml_path, "r") as f:
            cfg_dict = yaml.safe_load(f)

        cfg_dict = reconstruct_wandb_config(cfg_dict)
        return self.reset_from_dict(cfg_dict)
