# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Categorized Registry Module

This module provides a Registry class that facilitates the dynamic registration
and retrieval of items (functions, classes, or other objects) by using categories and names.
It is especially useful for organizing plugins, utilities, or different types of items
under logical groupings.

Key Features:
--------------
- **Dynamic Registration**: Easily register functions, classes, or other items under specific categories.
- **Decorator-Based Registration**: Use decorators to make the registration process concise and intuitive.
- **Organized Retrieval**: Retrieve registered items by specifying their category and name.
- **Error Handling**: Comprehensive error messages to alert users when items or categories are not found.
- **Listing Utilities**: Convenient methods for listing available categories and items.

Usage Example:
--------------
To register items under specific categories, use the @register decorator provided by the
Registry instance:

    registry = Registry()

    # Registering functions in the "greetings" category
    @registry.register(category="greetings")
    def greet(name):
        return f"Hello, {name}!"

    # Registering classes in the "classes" category
    @registry.register(category="classes")
    class MyClass:
        def say_hello(self):
            return "Hello from MyClass!"

To retrieve an item:

    greet_func = registry.get("greetings", "greet")
    print(greet_func("Alice"))  # Output: Hello, Alice!

To list all categories or items in a category:

    print(registry.list_categories())  # Output: ['greetings', 'classes']
    print(registry.list_items("greetings"))  # Output: ['greet']

This class provides a flexible and easy-to-use system for organizing and extending
code, making it ideal for plugin systems, modular design, and larger applications
where logical grouping of items is essential.
"""

from .singletons import Singleton


class ItemNotUsableError(Exception):
    pass


class Registry(Singleton):
    """
    A registry class that allows registration of items under multiple categories.

    This class can register items (functions, classes, etc.) dynamically,
    organize them by categories, and provide easy retrieval based on category and name.
    """

    def __init__(self):
        """
        Initializes an empty registry dictionary to store items by categories.
        """
        self._registry = {}

    def register(self, category: str, name: str = None, usable: bool = True):
        """
        A decorator to register an item (e.g., function or class) under a specific category and name.

        Args:
            category (str): The category under which the item will be registered.
            name (str, optional): The name to register the item under. If not provided, the item's __name__ is used.
            usable (bool, optional): Whether the decorated item is currently in a usable state. If False, throws error when
            get() is called with this item.

        Returns:
            function: The decorator function that registers the item.

        Raises:
            ValueError: If an item with the same name is already registered in the given category.
        """

        def decorator(item):
            nonlocal name
            if name is None:
                name = (
                    item.__name__
                )  # Use the item's name if no custom name is provided

            # Initialize the category if it doesn't exist
            if category not in self._registry:
                self._registry[category] = {}

            # Check for duplicate names within the category
            if name in self._registry[category]:
                raise ValueError(
                    f"Item '{name}' is already registered in category '{category}'."
                )

            # Register the item
            self._registry[category][name] = {"item": item, "usable": usable}
            item._registry_category = category
            item._registry_name = name
            return item

        return decorator

    def get(self, category, name):
        """
        Retrieve an item by its registered category and name.

        Args:
            category (str): The category of the item.
            name (str): The name of the item.

        Returns:
            object: The registered item.

        Raises:
            KeyError: If the specified category or name does not exist.
        """
        if category not in self._registry:
            raise KeyError(f"No category found with the name '{category}'.")
        if name not in self._registry[category]:
            raise KeyError(
                f"No item found with the name '{name}' in category '{category}'."
            )
        item_dict = self._registry[category][name]
        item = item_dict["item"]
        if not item_dict["usable"]:
            raise ItemNotUsableError(
                f"Item under {category=}, {name=}, {item=} has been indicated as not usable!"
            )
        return item

    def list_categories(self) -> list:
        """
        List all registered categories.

        Returns:
            list: A list of all category names.
        """
        return list(self._registry.keys())

    def list_items(self, category) -> list:
        """
        List all registered item names under a specified category.

        Args:
            category (str): The category for which to list item names.

        Returns:
            list: A list of all item names in the specified category.

        Raises:
            KeyError: If the specified category does not exist.
        """
        if category not in self._registry:
            raise KeyError(f"No category found with the name '{category}'.")
        return list(self._registry[category].keys())

    def pretty_print_registry(self) -> str:
        """
        Generates a formatted string representing the entire registry with different indents
        for categories and items, including the locations of the respective items.

        Returns:
            str: A formatted string representing the registry contents.
        """
        output = ["Registry Contents:"]
        for category, items in self._registry.items():
            output.append(f"Category: {category}")
            for name, item_dict in items.items():
                item = item_dict["item"]
                usable = item_dict["usable"]
                item_location = (
                    f"{item.__module__}.{item.__name__}"
                    if hasattr(item, "__module__") and hasattr(item, "__name__")
                    else "Unknown Location"
                )
                output.append(
                    f"  Item: {name} (Location: {item_location}, Usable: {usable})"
                )
        return "\n".join(output)

    def __repr__(self) -> str:
        return self.pretty_print_registry()


def instantiate_registry():
    """This is really only meant as a hack to instantiate all the registry.
    For this we just import all the files that use the registry.
    """
    from callbacks import custom, profiler, standard
    from dataset_manager import (
        grandtour_dataset,
        tartanground_dataset,
        waymo_dataset,
    )
    from models.model import vernata
    from models.point_transformer import point_transformer_v3m2_sonata
    from optimizer import optimizer, scheduler
    from orchestrator import stages
    from vernata_utils.data import transform
    from vernata_utils.metrics import core
