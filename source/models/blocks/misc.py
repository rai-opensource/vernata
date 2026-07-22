# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
from torch import nn


class ReturnFirstElement(nn.Module):
    def __init__(self):
        super(ReturnFirstElement, self).__init__()

    def forward(self, x, *args, **kwargs):
        return x
