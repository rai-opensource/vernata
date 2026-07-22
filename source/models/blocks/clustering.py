# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from typing import Type

import torch
import torch.nn as nn
from packaging import version
from torch.nn.init import trunc_normal_


class OnlineCluster(nn.Module):
    """
    Online clustering module that projects features to an embedding space
    and then assigns them to a set of learnable prototypes.

    This module uses a Multi-Layer Perceptron (MLP) to process input features,
    followed by L2 normalization. The normalized features are then passed
    through a linear layer representing the prototypes, where weight normalization
    is applied to the prototype weights.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 4096,
        embed_channels: int = 512,
        num_prototypes: int = 4096,
    ) -> None:
        """
        Initializes the OnlineCluster module.

        :param in_channels: Number of input channels (features).
        :type in_channels: int
        :param hidden_channels: Number of channels in the hidden layer of the MLP, defaults to 4096.
        :type hidden_channels: int, optional
        :param embed_channels: Number of channels in the embedding space (output of MLP), defaults to 512.
        :type embed_channels: int, optional
        :param num_prototypes: Number of cluster prototypes, defaults to 4096.
        :type num_prototypes: int, optional
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, embed_channels),
        )
        self.apply(self._init_weights)

        # Initialize prototype layer with weight normalization
        # The way weight_norm is applied and accessed differs slightly between torch versions
        if version.parse(torch.__version__) >= version.parse("2.1.0"):
            self.prototype: nn.Linear = torch.nn.utils.parametrizations.weight_norm(
                nn.Linear(embed_channels, num_prototypes, bias=False)
            )
            # Accessing the original weight before normalization to initialize
            # '.original0' is typically the name given by the parametrization
            self.prototype.parametrizations.weight.original0.data.fill_(1)
            self.prototype.parametrizations.weight.original0.requires_grad = False
            self.frozen_layers = ["prototype.parametrizations.weight.original0"]
        else:
            self.prototype: nn.Linear = torch.nn.utils.weight_norm(
                nn.Linear(embed_channels, num_prototypes, bias=False)
            )
            # For older versions, weight_g is the magnitude and weight_v is the direction
            self.prototype.weight_g.data.fill_(1)
            self.prototype.weight_g.requires_grad = False
            self.frozen_layers = ["prototype.weight_g"]

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """
        Initializes the weights of linear layers.

        Weights are initialized using a truncated normal distribution,
        and biases are initialized to zero.

        :param m: The module to initialize.
        :type m: nn.Module
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if (
                m.bias is not None
            ):  # Check if bias exists before trying to initialize it
                nn.init.constant_(m.bias, 0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the online clustering module.

        Projects input features to an embedding space, normalizes them,
        and then computes the similarity to the prototypes.

        :param feat: Input features tensor. Shape: (batch_size, in_channels)
        :type feat: torch.Tensor
        :return: Similarity scores between input features and prototypes. Shape: (batch_size, num_prototypes)
        :rtype: torch.Tensor
        """
        # Pass features through the MLP
        feat = self.mlp(feat)

        # Determine epsilon for normalization based on feature dtype to prevent division by zero
        eps = 1e-6 if feat.dtype == torch.float16 else 1e-12

        # L2 normalize the features
        feat = nn.functional.normalize(feat, dim=-1, p=2, eps=eps)

        # Compute similarity with prototypes
        # The prototype layer is a linear layer where weights are the prototypes
        similarity = self.prototype(feat)
        return similarity
