import torch
import timm


class TimmCNNEncoder(torch.nn.Module):
    def __init__(self, model_name: str = 'resnet50.tv_in1k', 
                 kwargs: dict = {'features_only': True, 'out_indices': (3,), 'pretrained': True, 'num_classes': 0}, 
                 pool: bool = True):
        super().__init__()
        assert kwargs.get('pretrained', False), 'only pretrained models are supported'
        self.model = timm.create_model(model_name, **kwargs)
        self.model_name = model_name
        if pool:
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
        else:
            self.pool = None
    
    def forward(self, x):
        out = self.model(x)
        if isinstance(out, list):
            assert len(out) == 1
            out = out[0]
        if self.pool:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out


class FineTunedResNet50Encoder(torch.nn.Module):
    def __init__(self, checkpoint_path: str, feature_stage: str = 'layer3', pool: bool = True):
        super().__init__()
        from NovelSolution.models.simclr import build_resnet_encoder, load_encoder_checkpoint

        self.model = build_resnet_encoder(backbone_name='resnet50', weights='random')
        checkpoint = load_encoder_checkpoint(self.model, checkpoint_path, device='cpu', strict=True)

        backbone_name = checkpoint.get('backbone_name')
        if backbone_name is not None and backbone_name != 'resnet50':
            raise ValueError(
                f"Checkpoint backbone is '{backbone_name}', expected 'resnet50' for CLAM feature extraction"
            )

        self.feature_stage = feature_stage
        self.pool = torch.nn.AdaptiveAvgPool2d(1) if pool else None

    def forward(self, x):
        out = self.model.forward_features(x, stage=self.feature_stage)
        if out.ndim == 4 and self.pool is not None:
            out = self.pool(out).squeeze(-1).squeeze(-1)
        return out
