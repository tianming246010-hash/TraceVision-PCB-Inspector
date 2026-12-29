#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自定义模块注册器。

Ultralytics 的 parse_model 通过 globals()[module_name] 解析 YAML 里的模块名，
所以把自定义模块注入 ultralytics.nn.tasks 的模块字典，就能在 YAML 中直接写 EMA，
无需修改 site-packages 里的文件。

用法：
    from src.custom_modules import register_custom_modules
    register_custom_modules()
    model = YOLO("configs/yolo11n_p2_ema.yaml")
"""

import torch
import torch.nn as nn


class EMA(nn.Module):
    """项目自定义分组卷积与通道、空间双门控。EMA 为历史权重兼容名，并非原论文实现。

    思路：把通道分组后并行做 1x1 与 3x3 卷积，分别获得通道级与局部空间级响应，
    再用空间注意力 + 通道注意力双路门控加权。对 PCB 这类弱纹理小目标场景，
    能强化铜箔边缘与缺陷区域的响应，参数增量很小。

    输入输出通道一致，可直接插入 backbone 或 neck。
    """

    def __init__(self, channels: int, factor: int = 8):
        super().__init__()
        factor = max(1, min(factor, channels))
        while factor > 1 and channels % factor != 0:
            factor -= 1
        self.groups = factor
        cg = channels // factor

        self.conv1 = nn.Conv2d(cg, cg, 1, bias=False)
        self.conv3 = nn.Conv2d(cg, cg, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        hidden = max(channels // 8, 4)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        g = self.groups
        xg = x.reshape(b * g, c // g, h, w)
        feat = self.act(self.conv1(xg) + self.conv3(xg))
        feat = self.bn(feat.reshape(b, c, h, w))

        ca = self.channel_att(feat)
        avg = torch.mean(feat, dim=1, keepdim=True)
        mx = torch.max(feat, dim=1, keepdim=True)[0]
        sa = self.spatial_att(torch.cat([avg, mx], dim=1))
        return x * ca * sa


def register_custom_modules():
    """把 EMA 注入 Ultralytics 命名空间，供 YAML 引用。"""
    import ultralytics.nn.tasks as tasks
    import ultralytics.nn.modules as modules

    for name in ("EMA",):
        cls = globals()[name]
        setattr(tasks, name, cls)
        setattr(modules, name, cls)
    return True


if __name__ == "__main__":
    register_custom_modules()
    for ch in (64, 128, 256):
        m = EMA(ch)
        y = m(torch.randn(2, ch, 40, 40))
        print(f"ch={ch} 输出={tuple(y.shape)} 参数={sum(p.numel() for p in m.parameters())}")
