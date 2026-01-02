"""
Attribute-related objectives for MAC-ReID.
Implements:
- Attribute prediction loss
- Cross-modal attribute consistency loss
- Confidence-weighted consistency loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_attribute_loss(image_attr_logits: dict, text_attr_logits: dict,
                           attr_labels: dict, confidence: torch.Tensor = None):
    """
    Compute attribute classification loss for both image and text branches.

    Args:
        image_attr_logits: Dict of {attr_name: (B, num_classes)} from image encoder
        text_attr_logits: Dict of {attr_name: (B, num_classes)} from text encoder
        attr_labels: Dict of {attr_name: (B,)} ground truth labels
        confidence: Optional (B,) confidence weights for each sample

    Returns:
        Total attribute classification loss
    """
    criterion = nn.CrossEntropyLoss(reduction='none')
    total_loss = 0.0
    num_attrs = 0

    for attr_name in image_attr_logits.keys():
        if attr_name not in attr_labels:
            continue


        # Image branch loss
        img_logits = image_attr_logits[attr_name]
        labels = attr_labels[attr_name].to(img_logits.device)
        img_loss = criterion(img_logits, labels)

        # Text branch loss
        txt_logits = text_attr_logits[attr_name]
        txt_loss = criterion(txt_logits, labels)

        # Combine losses
        attr_loss = (img_loss + txt_loss) / 2

        # Apply confidence weighting if provided
        if confidence is not None:
            attr_loss = attr_loss * confidence

        total_loss += attr_loss.mean()
        num_attrs += 1

    return total_loss / max(num_attrs, 1)


def compute_attribute_consistency_loss(image_attr_logits: dict, text_attr_logits: dict,
                                        confidence: torch.Tensor = None):
    """
    Compute cross-modal attribute consistency loss.
    Encourages image and text encoders to predict same attributes.

    Uses KL divergence between the two predictions.

    Args:
        image_attr_logits: Dict of {attr_name: (B, num_classes)} from image encoder
        text_attr_logits: Dict of {attr_name: (B, num_classes)} from text encoder
        confidence: Optional (B,) confidence weights for each sample

    Returns:
        Attribute consistency loss
    """
    total_loss = 0.0
    num_attrs = 0

    for attr_name in image_attr_logits.keys():
        if attr_name not in text_attr_logits:
            continue

        img_logits = image_attr_logits[attr_name]
        txt_logits = text_attr_logits[attr_name]

        # Convert to probabilities
        img_probs = F.softmax(img_logits, dim=-1)
        txt_probs = F.softmax(txt_logits, dim=-1)

        # Bidirectional KL divergence
        kl_i2t = F.kl_div(
            F.log_softmax(img_logits, dim=-1),
            txt_probs,
            reduction='none'
        ).sum(dim=-1)

        kl_t2i = F.kl_div(
            F.log_softmax(txt_logits, dim=-1),
            img_probs,
            reduction='none'
        ).sum(dim=-1)

        # Symmetric KL
        attr_loss = (kl_i2t + kl_t2i) / 2

        # Apply confidence weighting if provided
        if confidence is not None:
            attr_loss = attr_loss * confidence

        total_loss += attr_loss.mean()
        num_attrs += 1

    return total_loss / max(num_attrs, 1)


def compute_soft_attribute_loss(image_attr_logits: dict, text_attr_logits: dict,
                                 soft_labels: dict, confidence: torch.Tensor = None):
    """
    Compute attribute loss with soft labels (for ambiguous cases).

    Args:
        image_attr_logits: Dict of {attr_name: (B, num_classes)} from image encoder
        text_attr_logits: Dict of {attr_name: (B, num_classes)} from text encoder
        soft_labels: Dict of {attr_name: (B, num_classes)} soft probability labels
        confidence: Optional (B,) confidence weights for each sample

    Returns:
        Soft attribute loss
    """
    total_loss = 0.0
    num_attrs = 0

    for attr_name in image_attr_logits.keys():
        if attr_name not in soft_labels:
            continue

        labels = soft_labels[attr_name]  # (B, num_classes) probabilities

        # Image branch loss (cross-entropy with soft labels)
        img_logits = image_attr_logits[attr_name]
        img_log_probs = F.log_softmax(img_logits, dim=-1)
        img_loss = -(labels * img_log_probs).sum(dim=-1)

        # Text branch loss
        txt_logits = text_attr_logits[attr_name]
        txt_log_probs = F.log_softmax(txt_logits, dim=-1)
        txt_loss = -(labels * txt_log_probs).sum(dim=-1)

        # Combine losses
        attr_loss = (img_loss + txt_loss) / 2

        # Apply confidence weighting if provided
        if confidence is not None:
            attr_loss = attr_loss * confidence

        total_loss += attr_loss.mean()
        num_attrs += 1

    return total_loss / max(num_attrs, 1)


class AttributeHeads(nn.Module):
    """
    Attribute prediction heads for MAC-ReID.
    Predicts attributes from image and text features.
    """

    def __init__(self, embed_dim: int, attribute_num_classes: dict, dropout: float = 0.1):
        """
        Args:
            embed_dim: Dimension of input features (CLIP embedding dim)
            attribute_num_classes: Dict of {attr_name: num_classes}
            dropout: Dropout rate
        """
        super().__init__()
        self.attribute_names = list(attribute_num_classes.keys())

        # Shared projection layer
        self.shared_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Per-attribute classification heads
        self.attr_heads = nn.ModuleDict()
        for attr_name, num_classes in attribute_num_classes.items():
            self.attr_heads[attr_name] = nn.Linear(embed_dim // 2, num_classes)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, features: torch.Tensor) -> dict:
        """
        Predict attributes from features.

        Args:
            features: (B, embed_dim) feature tensor

        Returns:
            Dict of {attr_name: (B, num_classes)} logits
        """
        x = self.shared_proj(features)

        attr_logits = {}
        for attr_name in self.attribute_names:
            attr_logits[attr_name] = self.attr_heads[attr_name](x)

        return attr_logits


def compute_attribute_accuracy(attr_logits: dict, attr_labels: dict) -> dict:
    """
    Compute per-attribute accuracy.

    Args:
        attr_logits: Dict of {attr_name: (B, num_classes)} logits
        attr_labels: Dict of {attr_name: (B,)} labels

    Returns:
        Dict of {attr_name: accuracy}
    """
    accuracies = {}
    for attr_name in attr_logits.keys():
        if attr_name not in attr_labels:
            continue

        logits = attr_logits[attr_name]
        labels = attr_labels[attr_name].to(logits.device)

        preds = torch.argmax(logits, dim=-1)
        acc = (preds == labels).float().mean()
        accuracies[attr_name] = acc.item()

    return accuracies
