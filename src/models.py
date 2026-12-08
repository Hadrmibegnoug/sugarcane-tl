"""
Model definitions: pretrained backbones (timm), CNN from scratch,
and the freezing logic of the three transfer-learning strategies.
"""
import timm
import torch
import torch.nn as nn
from timm.layers.grn import GlobalResponseNorm


def _grn_forward_fp32(self, x):
    """ConvNeXtV2 GRN overflows in float16 (NaN loss): compute it in float32."""
    dtype = x.dtype
    x32 = x.float()
    x_g = x32.norm(p=2, dim=self.spatial_dim, keepdim=True)
    x_n = x_g / (x_g.mean(dim=self.channel_dim, keepdim=True) + self.eps)
    out = x32 + torch.addcmul(self.bias.float().view(self.wb_shape),
                              self.weight.float().view(self.wb_shape), x32 * x_n)
    return out.to(dtype)


GlobalResponseNorm.forward = _grn_forward_fp32

# All pretrained weights come from ImageNet-1k, so the comparison is fair.
TIMM_NAMES = {
    "efficientnetv2": "tf_efficientnetv2_s.in1k",
    "mobilenetv4": "mobilenetv4_conv_medium.e500_r224_in1k",
    "convnextv2": "convnextv2_tiny.fcmae_ft_in1k",
    "senet": "seresnet50.ra2_in1k",
}

# Modules unfrozen in PARTIAL fine-tuning = last stage(s) of the backbone + head.
PARTIAL_PREFIXES = {
    "efficientnetv2": ["blocks.4", "blocks.5", "conv_head", "bn2", "classifier"],
    "mobilenetv4": ["blocks.4", "conv_head", "norm_head", "classifier"],
    "convnextv2": ["stages.3", "head"],
    "senet": ["layer4", "fc"],
}


class ScratchCNN(nn.Module):
    """Baseline CNN trained from scratch: 4 conv blocks + GAP + dropout + FC."""

    def __init__(self, num_classes=5):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64),
                                      block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5),
                                        nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, num_classes, pretrained=True):
    """Return (model, mean, std). The ImageNet head is replaced by a new
    head with dropout 0.3 + Linear(num_classes)."""
    if name == "scratch":
        return ScratchCNN(num_classes), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    model = timm.create_model(TIMM_NAMES[name], pretrained=pretrained,
                              num_classes=num_classes, drop_rate=0.3)
    cfg = model.pretrained_cfg
    # Each model is normalised with the statistics used during its own
    # pretraining (ImageNet mean/std, except TF-EfficientNetV2 which uses 0.5/0.5).
    return model, tuple(cfg["mean"]), tuple(cfg["std"])


def head_param_names(model):
    """Names of the parameters of the new classification head."""
    clf = model.get_classifier()
    ids = {id(p) for p in clf.parameters()}
    return {n for n, p in model.named_parameters() if id(p) in ids}


def apply_strategy(model, name, strategy):
    """Freeze / unfreeze parameters according to the strategy.
    Returns two lists: head parameters and fine-tuned backbone parameters."""
    if name == "scratch":
        return list(model.parameters()), []

    head = head_param_names(model)
    for n, p in model.named_parameters():
        if strategy == "fe":            # feature extraction: only the head
            p.requires_grad = n in head
        elif strategy == "partial":     # last stage(s) + head
            p.requires_grad = n in head or any(
                n.startswith(pref) for pref in PARTIAL_PREFIXES[name])
        elif strategy == "full":        # everything
            p.requires_grad = True
        else:
            raise ValueError(strategy)

    head_params = [p for n, p in model.named_parameters() if n in head]
    backbone_params = [p for n, p in model.named_parameters()
                       if n not in head and p.requires_grad]
    return head_params, backbone_params


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
