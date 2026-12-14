"""Definition autonome du modele PyTorch transfert learning (backbone fige).
Importee par app_streamlit.py ; poids charges depuis model.safetensors (aucune dependance a ce script d'entrainement)."""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class CrackCNNTransfert(nn.Module):
    def __init__(self, backbone_feats):
        super().__init__()
        self.backbone = backbone_feats
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.tete = nn.Sequential(nn.Linear(1280, 32), nn.ReLU(), nn.Dropout(0.20), nn.Linear(32, 1))

    def embedding(self, image):
        x = (image - self.img_mean) / self.img_std
        return self.pooling(self.backbone(x)).flatten(1)

    def forward(self, image):
        """image float32 [0,1] NCHW -> logit (1 colonne). Sigmoid applique dans l'export ONNX / par l'app."""
        return self.tete(self.embedding(image))


def construire_modele():
    """Backbone SANS poids telecharges : tous les poids (ImageNet fige + tete) viennent du safetensors."""
    return CrackCNNTransfert(mobilenet_v2(weights=None).features)
