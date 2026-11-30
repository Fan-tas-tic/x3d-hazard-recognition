from __future__ import annotations
import torch
from mmaction.models import ActionDataPreprocessor
from mmaction.registry import MODELS
from check_dataloader import LABEL_TO_ID

X3D_MEAN = torch.tensor([114.75 / 255.0, 114.75 / 255.0, 114.75 / 255.0]).view(
    1, 3, 1, 1, 1
)
X3D_STD = torch.tensor([57.38 / 255.0, 57.38 / 255.0, 57.38 / 255.0]).view(
    1, 3, 1, 1, 1
)


def create_model():
    model_cfg = dict(
        type="Recognizer3D",
        backbone=dict(type="X3D", gamma_w=1, gamma_b=2.25, gamma_d=2.2),
        cls_head=dict(
            type="X3DHead",
            in_channels=432,
            num_classes=len(LABEL_TO_ID),
            spatial_type="avg",
            dropout_ratio=0.5,
            fc1_bias=False,
            average_clips="prob",
        ),
        data_preprocessor=dict(
            type=ActionDataPreprocessor,
            mean=[114.75, 114.75, 114.75],
            std=[57.38, 57.38, 57.38],
            format_shape="NCTHW",
        ),
        train_cfg=None,
        test_cfg=None,
    )
    return MODELS.build(model_cfg)


def load_model(checkpoint, device):
    model = create_model()
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.to(device).eval()


def logits(model, clips, device):
    x = clips.to(device, non_blocking=True).permute(0, 2, 1, 3, 4).contiguous()
    x = (x - X3D_MEAN.to(device)) / X3D_STD.to(device)
    return model.extract_feat(x.unsqueeze(1), stage="head")[0]
