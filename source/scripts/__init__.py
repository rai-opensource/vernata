# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
"""
Singleton Utility Module

This module provides a robust implementation of the Singleton design pattern
using Python's metaclasses. The Singleton pattern ensures that a class has only 
one instance throughout the application lifecycle, and provides a global point of 
access to that instance. 

Key Features:
- **SingletonMeta**: A metaclass that enforces the Singleton pattern.
- **Singleton Base Class**: Simplifies the creation of singleton classes with added 
  functionality like reset and instantiation checks.
- **Reset Functionality**: Allows resetting singletons for controlled testing or 
  reinitialization scenarios.
- **Code Completion Support**: Designed for IDEs like VSCode to enable full 
  introspection and code completion for singleton attributes and methods.

Usage:
1. Inherit from the `Singleton` base class to create a singleton.
2. Use the `reset` method to clear the singleton instance if needed.
3. Use `reset_singletons` to reset multiple singleton instances at once.

Example:
    class MySingleton(Singleton):
        def __init__(self, value):
            super().__init__(name_of_class=MySingleton)
            self.value = value

        def do_something(self):
            return f"My value is {self.value}"

    singleton = MySingleton("example")
    print(singleton.do_something())  # Outputs: My value is example
"""

from typing import Iterable


class SingletonNotInstantiatedException(Exception):
    pass


class WrongWrappedObjectException(Exception):
    pass


class ProhibitedSingletonOverwriteException(Exception):
    pass


class SingletonMeta(type):
    """
    A metaclass for creating singleton classes.
    Ensures only one instance of the class is created.
    """

    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            # If no instance exists, create one and store it.
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        return cls._instances[cls]

    def reset_instance(cls):
        """Resets the singleton instance for this class."""
        if cls in cls._instances:
            del cls._instances[cls]

    def is_instantiated(cls):
        """Checks if a singleton instance exists."""
        return cls in cls._instances


# Example Singleton Wrapper Class
class Singleton(metaclass=SingletonMeta):
    """
    Base class for singletons.
    Inherit from this class to create a singleton.
    """

    def __init__(self, name_of_class: type, allow_overwrite: bool = False):
        self._name_of_class = name_of_class
        self._allow_overwrite = allow_overwrite
        self._is_instantiated = True
        if not isinstance(self, name_of_class):
            raise WrongWrappedObjectException(
                f"Wrapped object must be of type {self._name_of_class}!"
            )

    @classmethod
    def reset(cls):
        """Resets the singleton instance."""
        SingletonMeta.reset_instance(cls)

    @classmethod
    def is_instantiated(cls):
        """Checks if the singleton instance has been instantiated."""
        return SingletonMeta.is_instantiated(cls)


def reset_singletons(singletons: Iterable[SingletonMeta]):
    """
    Resets multiple singleton instances.
    """
    for singleton in singletons:
        singleton.reset()
