# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Convolution modules."""

import math

import numpy as np
import torch
import torch.nn as nn

__all__ = (
    "Conv",
    "Conv2",
    "LightConv",
    "DWConv",
    "DWConvTranspose2d",
    "ConvTranspose",
    "Focus",
    "GhostConv",
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "Concat",
    "RepConv",
    "Index",
    "DSConv",
    "DPD",
    "PDPD",
    "SMDG",
)


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply convolution and activation without batch normalization."""
        return self.act(self.conv(x))


class Conv2(Conv):
    """Simplified RepConv module with Conv fusing."""

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__(c1, c2, k, s, p, g=g, d=d, act=act)
        self.cv2 = nn.Conv2d(c1, c2, 1, s, autopad(1, p, d), groups=g, dilation=d, bias=False)  # add 1x1 conv

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x) + self.cv2(x)))

    def forward_fuse(self, x):
        """Apply fused convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def fuse_convs(self):
        """Fuse parallel convolutions."""
        w = torch.zeros_like(self.conv.weight.data)
        i = [x // 2 for x in w.shape[2:]]
        w[:, :, i[0] : i[0] + 1, i[1] : i[1] + 1] = self.cv2.weight.data.clone()
        self.conv.weight.data += w
        self.__delattr__("cv2")
        self.forward = self.forward_fuse

class DSConv(nn.Module):
    """The Basic Depthwise Separable Convolution."""
    def __init__(self, c_in, c_out, k=3, s=1, p=None, d=1, bias=False):
        super().__init__()
        if p is None:
            p = (d * (k - 1)) // 2
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size=k, stride=s,
            padding=p, dilation=d, groups=c_in, bias=bias
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, 1, 0, bias=bias)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return self.act(self.bn(x))


class DPD(nn.Module):
    """Dual-path detail-preserving stride-2 downsampling."""

    def __init__(self, c1, c2):
        """Build detail and context paths with channel-wise gated fusion."""
        super().__init__()
        self.detail = nn.Sequential(
            nn.PixelUnshuffle(2),
            Conv(c1 * 4, c2, 1, 1),
            Conv(c2, c2, 3, 1, g=c2),
        )
        self.context = nn.Sequential(nn.AvgPool2d(2, 2), Conv(c1, c2, 1, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Conv2d(c2 * 2, c2, 1, groups=c2, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        """Downsample while adaptively blending local detail and smooth context."""
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError(f"DPD requires even spatial dimensions, got {tuple(x.shape[-2:])}")
        detail = self.detail(x)
        context = self.context(x)
        batch, channels = detail.shape[:2]
        gate_input = torch.stack((self.pool(detail), self.pool(context)), dim=2).reshape(
            batch, channels * 2, 1, 1
        )
        alpha = self.gate(gate_input).sigmoid()
        return alpha * detail + (1.0 - alpha) * context


class PDPD(nn.Module):
    """Pollen detail-preserving first downsampling with a baseline-preserving low-frequency path."""

    def __init__(self, c1, c2, k=3, s=2, p=None, g=1, d=1, act=True, reduction=4, detail_prior=0.01):
        """Keep the original Conv parameters and add a lightweight SpaceToDepth detail residual."""
        super().__init__()
        if k != 3 or s != 2 or g != 1 or d != 1:
            raise ValueError(f"PDPD is restricted to a 3x3 stride-2 first layer, got k={k}, s={s}, g={g}, d={d}")
        if not 0.0 < detail_prior < 0.5:
            raise ValueError(f"detail_prior must be in (0, 0.5), got {detail_prior}")

        # These names intentionally match Conv so model.0.conv/bn pretrained tensors transfer verbatim.
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.space_to_depth = nn.PixelUnshuffle(2)
        self.detail_conv = nn.Conv2d(c1 * 4, c2, 1, 1, 0, bias=False)
        self.detail_bn = nn.BatchNorm2d(c2)
        self.detail_act = Conv.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        hidden = max(c2 // max(int(reduction), 1), 4)
        self.gate_pool = nn.AdaptiveAvgPool2d(1)
        self.gate_reduce = nn.Conv2d(c2 * 2, hidden, 1, bias=True)
        self.gate_act = nn.SiLU()
        self.gate_expand = nn.Conv2d(hidden, c2, 1, bias=True)
        nn.init.zeros_(self.gate_expand.weight)
        prior_logit = float(torch.logit(torch.tensor(detail_prior)))
        nn.init.constant_(self.gate_expand.bias, prior_logit)
        self._last_gate = None

    def forward(self, x):
        """Blend the pretrained-compatible low-frequency response with a low-amplitude detail response."""
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError(f"PDPD requires even spatial dimensions, got {tuple(x.shape[-2:])}")
        low = self.act(self.bn(self.conv(x)))
        detail = self.detail_act(self.detail_bn(self.detail_conv(self.space_to_depth(x))))
        if low.shape != detail.shape:
            raise RuntimeError(f"PDPD branch shape mismatch: low={tuple(low.shape)}, detail={tuple(detail.shape)}")
        gate_features = self.gate_pool(torch.cat((low, detail), dim=1))
        gate = self.gate_expand(self.gate_act(self.gate_reduce(gate_features))).sigmoid()
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            self._last_gate = gate.detach()
        return (1.0 - gate) * low + gate * detail

    def forward_fuse(self, x):
        """Forward after both branch BatchNorm layers have been fused for deployment."""
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError(f"PDPD requires even spatial dimensions, got {tuple(x.shape[-2:])}")
        low = self.act(self.conv(x))
        detail = self.detail_act(self.detail_conv(self.space_to_depth(x)))
        if low.shape != detail.shape:
            raise RuntimeError(f"PDPD branch shape mismatch: low={tuple(low.shape)}, detail={tuple(detail.shape)}")
        gate_features = self.gate_pool(torch.cat((low, detail), dim=1))
        gate = self.gate_expand(self.gate_act(self.gate_reduce(gate_features))).sigmoid()
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            self._last_gate = gate.detach()
        return (1.0 - gate) * low + gate * detail

    def gate_statistics(self):
        """Return detached diagnostics without adding tensors to the state dict."""
        if self._last_gate is None:
            return None
        gate = self._last_gate.float()
        return {
            "mean": float(gate.mean()),
            "std": float(gate.std(unbiased=False)),
            "min": float(gate.min()),
            "max": float(gate.max()),
            "saturated_fraction": float(((gate < 0.001) | (gate > 0.999)).float().mean()),
        }


class SMDG(nn.Module):
    """Staining-morphology dual-gated enhancement for shallow pollen features."""

    def __init__(self, channels, eps=1e-6, layer_scale=1e-2):
        """Build lightweight staining statistics and morphology branches."""
        super().__init__()
        self.eps = eps
        self.stain_projection = nn.Conv2d(channels * 2, channels, 1, groups=channels, bias=True)
        self.local_morphology = Conv(channels, channels, 3, 1, g=channels)
        self.context_morphology = Conv(channels, channels, 3, 1, g=channels, d=2)
        self.stain_to_morph_gate = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)
        self.morph_to_stain_gate = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)
        self.stain_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale)))
        self.morph_scale = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale)))

    @staticmethod
    def channel_mean_std(x, eps=1e-6):
        """Return per-channel spatial mean and population standard deviation."""
        values = x.float()
        mean = values.mean(dim=(2, 3), keepdim=True)
        variance = (values - mean).square().mean(dim=(2, 3), keepdim=True)
        return mean.to(x.dtype), (variance + eps).sqrt().to(x.dtype)

    def forward(self, x):
        """Enhance staining and morphology evidence through reciprocal gates."""
        mean, std = self.channel_mean_std(x, self.eps)
        batch, channels = mean.shape[:2]
        statistics = torch.stack((mean, std), dim=2).reshape(batch, channels * 2, 1, 1)
        stain = x * self.stain_projection(statistics).sigmoid()

        high_frequency = x - nn.functional.avg_pool2d(x, 3, 1, 1)
        morphology = self.local_morphology(high_frequency) + self.context_morphology(x)
        stain_gate = self.stain_to_morph_gate(stain).sigmoid()
        morphology_gate = self.morph_to_stain_gate(morphology).sigmoid()
        return x + self.stain_scale * morphology_gate * stain + self.morph_scale * stain_gate * morphology

class LightConv(nn.Module):
    """
    Light convolution with args(ch_in, ch_out, kernel).

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, c2, k=1, act=nn.ReLU()):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        """Apply 2 convolutions to input tensor."""
        return self.conv2(self.conv1(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):  # ch_in, ch_out, kernel, stride, dilation, activation
        """Initialize Depth-wise convolution with given parameters."""
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):  # ch_in, ch_out, kernel, stride, padding, padding_out
        """Initialize DWConvTranspose2d class with given parameters."""
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ConvTranspose(nn.Module):
    """Convolution transpose 2d layer."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=2, s=2, p=0, bn=True, act=True):
        """Initialize ConvTranspose2d layer with batch normalization and activation function."""
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(c1, c2, k, s, p, bias=not bn)
        self.bn = nn.BatchNorm2d(c2) if bn else nn.Identity()
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Applies transposed convolutions, batch normalization and activation to input."""
        return self.act(self.bn(self.conv_transpose(x)))

    def forward_fuse(self, x):
        """Applies activation and convolution transpose operation to input."""
        return self.act(self.conv_transpose(x))


class Focus(nn.Module):
    """Focus wh information into c-space."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initializes Focus object with user defined channel, convolution, padding, group and activation values."""
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)
        # self.contract = Contract(gain=2)

    def forward(self, x):
        """
        Applies convolution to concatenated tensor and returns the output.

        Input shape is (b,c,w,h) and output shape is (b,4c,w/2,h/2).
        """
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))
        # return self.conv(self.contract(x))


class GhostConv(nn.Module):
    """Ghost Convolution https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """Initializes Ghost Convolution module with primary and cheap operations for efficient feature learning."""
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """Forward propagation through a Ghost Bottleneck layer with skip connection."""
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class RepConv(nn.Module):
    """
    RepConv is a basic rep-style block, including training and deploy status.

    This module is used in RT-DETR.
    Based on https://github.com/DingXiaoH/RepVGG/blob/main/repvgg.py
    """

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=3, s=1, p=1, g=1, d=1, act=True, bn=False, deploy=False):
        """Initializes Light Convolution layer with inputs, outputs & optional activation function."""
        super().__init__()
        assert k == 3 and p == 1
        self.g = g
        self.c1 = c1
        self.c2 = c2
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        self.bn = nn.BatchNorm2d(num_features=c1) if bn and c2 == c1 and s == 1 else None
        self.conv1 = Conv(c1, c2, k, s, p=p, g=g, act=False)
        self.conv2 = Conv(c1, c2, 1, s, p=(p - k // 2), g=g, act=False)

    def forward_fuse(self, x):
        """Forward process."""
        return self.act(self.conv(x))

    def forward(self, x):
        """Forward process."""
        id_out = 0 if self.bn is None else self.bn(x)
        return self.act(self.conv1(x) + self.conv2(x) + id_out)

    def get_equivalent_kernel_bias(self):
        """Returns equivalent kernel and bias by adding 3x3 kernel, 1x1 kernel and identity kernel with their biases."""
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        """Pads a 1x1 tensor to a 3x3 tensor."""
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        """Generates appropriate kernels and biases for convolution by fusing branches of the neural network."""
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        """Combines two convolution layers into a single layer and removes unused attributes from the class."""
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "bn"):
            self.__delattr__("bn")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")


class ChannelAttention(nn.Module):
    """Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet."""

    def __init__(self, channels: int) -> None:
        """Initializes the class and sets the basic configurations and instance variables required."""
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies forward pass using activation on convolutions of the input, optionally using batch normalization."""
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    """Spatial-attention module."""

    def __init__(self, kernel_size=7):
        """Initialize Spatial-attention module with kernel size argument."""
        super().__init__()
        assert kernel_size in {3, 7}, "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Apply channel and spatial attention on input for feature recalibration."""
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given input channel (c1) and kernel size."""
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """Applies the forward pass through C1 module."""
        return self.spatial_attention(self.channel_attention(x))


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Concatenates a list of tensors along a specified dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass for the YOLOv8 mask Proto module."""
        return torch.cat(x, self.d)


class Index(nn.Module):
    """Returns a particular index of the input."""

    def __init__(self, c1, c2, index=0):
        """Returns a particular index of the input."""
        super().__init__()
        self.index = index

    def forward(self, x):
        """
        Forward pass.

        Expects a list of tensors as input.
        """
        return x[self.index]
