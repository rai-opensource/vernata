# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import warnings

from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.basecontainer import BaseContainer

from .logging_manager import get_logger
from .registry import Registry

logger = get_logger(__file__)
registry = Registry()


def auto_get_dict(
    config_node: DictConfig,
    name_of_class: str | None = None,
    return_name: bool = False,
    return_as_dict: bool = True,
) -> dict | tuple[dict, str]:
    if not isinstance(config_node, BaseContainer):
        config_node = OmegaConf.create(config_node)

    # Get registry name
    if name_of_class is None:
        name = config_node._registry_name_
    else:
        name = name_of_class
    if name is None:
        return None
    # Get keyword arguments for the instantiation and update with ours
    config_kwargs = config_node.get(name, default_value=DictConfig({}))
    # Get the _kwargs as dict, making sure all relative attributes are resolved
    if return_as_dict:
        config_kwargs_dict = OmegaConf.to_container(config_kwargs)
    else:
        config_kwargs_dict = config_kwargs

    if return_name:
        return config_kwargs_dict, name
    else:
        return config_kwargs_dict


def auto_get_class(
    config_node: DictConfig,
    name_of_class: str | None = None,
    return_omegaconf: bool = False,
    **kwargs,
):
    if not isinstance(config_node, BaseContainer):
        config_node = OmegaConf.create(config_node)

    # Get registry category and type of class we want to instantiate from
    category_name = config_node._registry_category_
    auto_get_dict_result = auto_get_dict(
        config_node=config_node, name_of_class=name_of_class, return_name=True
    )
    if auto_get_dict_result is None:
        return None

    config_kwargs_dict, name = auto_get_dict_result
    # Overwrite and extend the kwargs from the config with the ones given
    for key, value in kwargs.items():
        if key in config_kwargs_dict:
            warnings.warn(
                f"Overwriting {key}={value} in auto instantiation of {config_node}"
            )
        config_kwargs_dict[key] = value
    # Get the class from the registry
    _Class = registry.get(category_name, name)

    if return_omegaconf:
        config_kwargs = OmegaConf.create(config_kwargs_dict)
    else:
        config_kwargs = config_kwargs_dict
    return _Class, config_kwargs


def auto_instantiate_class(
    config_node: DictConfig, name_of_class: str | None = None, **kwargs
):
    """Given the entry in the config, automatically instantiate the class.
    A default entry in the config should look like this.
    See also the codes structure explanation markdown for more explanation.

    '''
    reduce_2d:                          # name of the category under which that class is an option
        _registry_name_: "mean"           # type of class we want to instantiate (how it is registered)
        _registry_category_: "reduce_2d"  # the category under which this type of class is registered
        mean:                           # any keyword arguments for that type of class
            kwarg1: ""
            kwarg2: ""
    '''

    Args:
        config_node (DictConfig): The config node to instantiate from (here the reduced_2d).
        name_of_class (str | None): Overwrites type if not None. Defaults to None.
        kwargs (dict): any kwargs to overwrite or add in the config dictionary

    Returns:
        An object of the class being instantiated.
    """
    get_class_output = auto_get_class(
        config_node=config_node, name_of_class=name_of_class, **kwargs
    )
    if get_class_output is None:
        return None
    else:
        _Class, config_kwargs_dict = get_class_output
    # Instantiate the object from given class with given keyword arguments
    _object = _Class(**config_kwargs_dict)
    return _object


def auto_instantiate_classes_from_list(
    config_node: DictConfig, names_of_classes: list[str] | None = None, **kwargs
):
    """Auto-instantiates multiple classes if the registry_name is a list

    Args:
        config_node (DictConfig): The config node to instantiate from (here the reduced_2d).
        names_of_classes (list[str] | None): Overwrites type if not None. Defaults to None.
        kwargs (dict): any kwargs to overwrite or add in the config dictionary, done in all.

    Returns:
        An object of the class being instantiated.
    """
    if names_of_classes is None:
        names = config_node._registry_name_
    else:
        names = names_of_classes

    assert isinstance(names, ListConfig)

    objects = []
    for name in names:
        object_ = auto_instantiate_class(
            config_node=config_node, name_of_class=name, **kwargs
        )
        objects.append(object_)

    return objects


def auto_instantiate_classes_from_dict_of_lists(
    config_node: DictConfig,
    dict_of_classes: dict[str, list[str]] | None = None,
    **kwargs,
):
    """Auto-instantiates multiple classes if the registry_name is a list

    Args:
        config_node (DictConfig): The config node to instantiate from (here the reduced_2d).
        names_of_classes (list[str] | None): Overwrites type if not None. Defaults to None.
        kwargs (dict): any kwargs to overwrite or add in the config dictionary, done in all.

    Returns:
        An object of the class being instantiated.
    """
    if dict_of_classes is None:
        dict_config = config_node._registry_name_
    else:
        dict_config = OmegaConf.create(dict_of_classes)

    assert isinstance(dict_config, DictConfig)

    objects_dict = {}
    for name, class_es in dict_config.items():
        if isinstance(class_es, (list, ListConfig)):
            object_s = auto_instantiate_classes_from_list(
                config_node=config_node, names_of_classes=class_es, **kwargs
            )
        else:
            object_s = auto_instantiate_class(
                config_node=config_node, name_of_class=class_es, **kwargs
            )
        objects_dict[name] = object_s

    return objects_dict
