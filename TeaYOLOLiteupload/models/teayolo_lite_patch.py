import torch
import torch.nn as nn

from ultralytics.nn.modules.head import Detect
from ultralytics.nn.modules.conv import Conv

import ultralytics.nn.modules as modules
import ultralytics.nn.modules.head as head
import ultralytics.nn.tasks as tasks
import ultralytics.nn.modules.block as block


# Save original YOLO C3k2 to avoid recursive replacement
OriginalC3k2 = block.C3k2


class LRCAMFeatureEnhancer(nn.Module):
    """
    Lightweight Residual Context-Aware Module.

    This module enhances deep feature maps through lightweight texture-context
    extraction and residual attention. It corresponds to the LRCAM design in
    the manuscript.
    """

    def __init__(self, channels):
        super().__init__()

        mid_channels = channels // 2

        self.group_conv1x1_proj = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        self.dwconv_texture = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=(1, 3),
                stride=1,
                padding=(0, 1),
                groups=mid_channels,
                bias=False
            ),
            nn.BatchNorm2d(mid_channels),
            nn.Sigmoid()
        )

        self.dwconv_context = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=(3, 1),
                stride=1,
                padding=(1, 0),
                groups=mid_channels,
                bias=False
            ),
            nn.BatchNorm2d(mid_channels),
            nn.Sigmoid()
        )

        self.enhanced_feature_conv = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU()
        )

        self.add_and_output_bn = nn.BatchNorm2d(channels)
        nn.init.constant_(self.add_and_output_bn.weight, 0)

    def forward(self, x):
        shortcut = x

        feat = self.group_conv1x1_proj(x)

        attention_map = self.dwconv_texture(feat) + self.dwconv_context(feat)

        enhanced_feat = self.enhanced_feature_conv(feat * attention_map)

        concat_feat = torch.cat([feat, enhanced_feat], dim=1)

        return shortcut + self.add_and_output_bn(concat_feat)


class C3k2WithLRCAM(OriginalC3k2):
    """
    C3k2 module with an optional LRCAM feature enhancer.

    The module inherits the original C3k2 implementation and inserts LRCAM
    into deep feature layers to enhance context-aware feature representation.
    """

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)

        # Keep this condition consistent with the experimental setting.
        # If YOLOv11n does not trigger this branch, use c2 >= 256 instead.
        if c2 > 256:
            self.attention_dual_stream = LRCAMFeatureEnhancer(c2)

    def forward(self, x):
        y = super().forward(x)

        if hasattr(self, "attention_dual_stream"):
            return self.attention_dual_stream(y)

        return y


class DWSeparableConv(nn.Module):
    """
    Depthwise separable convolution block.
    """

    def __init__(self, c1, c2, k=3, s=1, act=True):
        super().__init__()

        self.dw = Conv(c1, c1, k, s, g=c1, act=act)
        self.pw = Conv(c1, c2, 1, 1, act=act)

    def forward(self, x):
        return self.pw(self.dw(x))


class DPCGDetectHead(Detect):
    """
    Lightweight task-aware detection head based on depthwise separable
    convolution. It reconstructs the regression and classification branches
    for efficient pest and disease detection.
    """

    def __init__(self, nc=80, ch=()):
        super().__init__(nc, ch)

        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))

        self.cv2 = nn.ModuleList(
            nn.Sequential(
                DWSeparableConv(x, c2, 3),
                DWSeparableConv(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, kernel_size=1)
            )
            for x in ch
        )

        self.cv3 = nn.ModuleList(
            nn.Sequential(
                DWSeparableConv(x, c3, 3),
                DWSeparableConv(c3, c3, 3),
                nn.Conv2d(c3, self.nc, kernel_size=1)
            )
            for x in ch
        )


def register_teayolo_lite_modules():
    """
    Register custom TeaYOLO-Lite modules into Ultralytics.

    This function must be called before creating YOLO(yaml_path) or loading
    a TeaYOLO-Lite checkpoint.
    """

    block.C3k2 = C3k2WithLRCAM
    modules.C3k2 = C3k2WithLRCAM
    tasks.C3k2 = C3k2WithLRCAM

    modules.Detect = DPCGDetectHead
    head.Detect = DPCGDetectHead
    tasks.Detect = DPCGDetectHead
