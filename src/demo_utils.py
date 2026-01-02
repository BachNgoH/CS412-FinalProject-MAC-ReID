"""
Demo utilities for MAC-ReID interactive demo.
Provides functions for attribute prediction, visualization, and feature extraction.
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from PIL import Image
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from irra_datasets.rstpreid_augmented import ATTRIBUTE_VOCAB, ATTRIBUTE_NUM_CLASSES


def predict_attributes(model, image_features: torch.Tensor, text_features: torch.Tensor) -> Dict:
    """
    Predict attributes from image and text features.
    
    Args:
        model: MAC-ReID model with attribute heads
        image_features: (B, D) image feature tensor
        text_features: (B, D) text feature tensor
    
    Returns:
        Dictionary with:
        - 'image_attr_logits': Dict of {attr_name: (B, num_classes)} logits
        - 'text_attr_logits': Dict of {attr_name: (B, num_classes)} logits
        - 'image_attr_probs': Dict of {attr_name: (B, num_classes)} probabilities
        - 'text_attr_probs': Dict of {attr_name: (B, num_classes)} probabilities
        - 'image_attr_preds': Dict of {attr_name: (B,)} predicted class indices
        - 'text_attr_preds': Dict of {attr_name: (B,)} predicted class indices
    """
    results = {}
    
    # Check if model has attribute heads
    if not hasattr(model, 'image_attr_head') or not hasattr(model, 'text_attr_head'):
        return None
    
    with torch.no_grad():
        # Get attribute predictions
        image_attr_logits = model.image_attr_head(image_features)
        text_attr_logits = model.text_attr_head(text_features)
        
        # Convert to probabilities
        image_attr_probs = {k: F.softmax(v, dim=-1) for k, v in image_attr_logits.items()}
        text_attr_probs = {k: F.softmax(v, dim=-1) for k, v in text_attr_logits.items()}
        
        # Get predicted classes
        image_attr_preds = {k: torch.argmax(v, dim=-1) for k, v in image_attr_logits.items()}
        text_attr_preds = {k: torch.argmax(v, dim=-1) for k, v in text_attr_logits.items()}
    
    results = {
        'image_attr_logits': image_attr_logits,
        'text_attr_logits': text_attr_logits,
        'image_attr_probs': image_attr_probs,
        'text_attr_probs': text_attr_probs,
        'image_attr_preds': image_attr_preds,
        'text_attr_preds': text_attr_preds,
    }
    
    return results


def get_attribute_string(attr_name: str, class_idx: int) -> str:
    """Convert attribute class index to string value."""
    vocab = ATTRIBUTE_VOCAB.get(attr_name, [])
    if 0 <= class_idx < len(vocab):
        return vocab[class_idx]
    return "unknown"


def format_attribute_predictions(attr_predictions: Dict, batch_idx: int = 0) -> Dict:
    """
    Format attribute predictions for display.
    
    Args:
        attr_predictions: Output from predict_attributes()
        batch_idx: Which sample in the batch to format (default: 0)
    
    Returns:
        Dictionary with formatted predictions:
        {
            'image': {attr_name: {'class': str, 'confidence': float}},
            'text': {attr_name: {'class': str, 'confidence': float}},
            'consistency': {attr_name: float}  # KL divergence
        }
    """
    if attr_predictions is None:
        return None
    
    formatted = {
        'image': {},
        'text': {},
        'consistency': {}
    }
    
    for attr_name in attr_predictions['image_attr_preds'].keys():
        # Image predictions
        img_pred_idx = attr_predictions['image_attr_preds'][attr_name][batch_idx].item()
        img_prob = attr_predictions['image_attr_probs'][attr_name][batch_idx, img_pred_idx].item()
        img_class = get_attribute_string(attr_name, img_pred_idx)
        
        formatted['image'][attr_name] = {
            'class': img_class,
            'confidence': img_prob
        }
        
        # Text predictions
        txt_pred_idx = attr_predictions['text_attr_preds'][attr_name][batch_idx].item()
        txt_prob = attr_predictions['text_attr_probs'][attr_name][batch_idx, txt_pred_idx].item()
        txt_class = get_attribute_string(attr_name, txt_pred_idx)
        
        formatted['text'][attr_name] = {
            'class': txt_class,
            'confidence': txt_prob
        }
        
        # Compute consistency (KL divergence)
        img_probs = attr_predictions['image_attr_probs'][attr_name][batch_idx]
        txt_probs = attr_predictions['text_attr_probs'][attr_name][batch_idx]
        
        kl_i2t = F.kl_div(
            F.log_softmax(img_probs.unsqueeze(0), dim=-1),
            txt_probs.unsqueeze(0),
            reduction='sum'
        ).item()
        
        kl_t2i = F.kl_div(
            F.log_softmax(txt_probs.unsqueeze(0), dim=-1),
            img_probs.unsqueeze(0),
            reduction='sum'
        ).item()
        
        formatted['consistency'][attr_name] = (kl_i2t + kl_t2i) / 2.0
    
    return formatted


def create_attribute_comparison_chart(formatted_predictions: Dict) -> go.Figure:
    """
    Create an interactive Plotly chart comparing image and text attribute predictions.
    
    Args:
        formatted_predictions: Output from format_attribute_predictions()
    
    Returns:
        Plotly figure object
    """
    if formatted_predictions is None:
        return None
    
    attr_names = list(formatted_predictions['image'].keys())
    n_attrs = len(attr_names)
    
    # Create subplots
    fig = make_subplots(
        rows=n_attrs, cols=1,
        subplot_titles=attr_names,
        vertical_spacing=0.15,
        row_heights=[1] * n_attrs
    )
    
    for i, attr_name in enumerate(attr_names):
        img_data = formatted_predictions['image'][attr_name]
        txt_data = formatted_predictions['text'][attr_name]
        consistency = formatted_predictions['consistency'][attr_name]
        
        # Get vocabulary for this attribute
        vocab = ATTRIBUTE_VOCAB.get(attr_name, [])
        
        # Create bar chart
        fig.add_trace(
            go.Bar(
                name='Image',
                x=[img_data['class']],
                y=[img_data['confidence']],
                marker_color='lightblue',
                text=[f"{img_data['confidence']:.2f}"],
                textposition='auto',
                showlegend=(i == 0)
            ),
            row=i+1, col=1
        )
        
        fig.add_trace(
            go.Bar(
                name='Text',
                x=[txt_data['class']],
                y=[txt_data['confidence']],
                marker_color='lightcoral',
                text=[f"{txt_data['confidence']:.2f}"],
                textposition='auto',
                showlegend=(i == 0)
            ),
            row=i+1, col=1
        )
        
        # Add consistency score as annotation
        fig.add_annotation(
            text=f"Consistency: {consistency:.3f}",
            xref=f"x{i+1 if i > 0 else ''}",
            yref=f"y{i+1 if i > 0 else ''}",
            x=0.5, y=0.9,
            xanchor='center',
            showarrow=False,
            font=dict(size=10, color='gray'),
            row=i+1, col=1
        )
    
    fig.update_layout(
        height=200 * n_attrs,
        title_text="Attribute Predictions: Image vs Text",
        showlegend=True,
        barmode='group'
    )
    
    return fig


def create_attribute_table(formatted_predictions: Dict) -> List[Dict]:
    """
    Create a table-friendly format for attribute predictions.
    
    Args:
        formatted_predictions: Output from format_attribute_predictions()
    
    Returns:
        List of dictionaries for table display
    """
    if formatted_predictions is None:
        return []
    
    table_data = []
    for attr_name in formatted_predictions['image'].keys():
        img_data = formatted_predictions['image'][attr_name]
        txt_data = formatted_predictions['text'][attr_name]
        consistency = formatted_predictions['consistency'][attr_name]
        
        table_data.append({
            'Attribute': attr_name.replace('_', ' ').title(),
            'Image Prediction': img_data['class'],
            'Image Confidence': f"{img_data['confidence']:.3f}",
            'Text Prediction': txt_data['class'],
            'Text Confidence': f"{txt_data['confidence']:.3f}",
            'Consistency': f"{consistency:.3f}",
            'Match': '✓' if img_data['class'] == txt_data['class'] else '✗'
        })
    
    return table_data


def extract_gallery_features_batch(
    model,
    gallery_paths: List[str],
    transform,
    device: torch.device,
    batch_size: int = 16
) -> Tuple[torch.Tensor, List[str]]:
    """
    Extract features for gallery images in batches.
    
    Args:
        model: MAC-ReID model
        gallery_paths: List of image file paths
        transform: Image transform pipeline
        device: Device to run inference on
        batch_size: Batch size for processing
    
    Returns:
        Tuple of (features tensor, valid_paths list)
    """
    features_list = []
    valid_paths = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(gallery_paths), batch_size):
            batch_paths = gallery_paths[i:i + batch_size]
            batch_images = []
            batch_valid = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    img_tensor = transform(img)
                    batch_images.append(img_tensor)
                    batch_valid.append(path)
                except Exception as e:
                    continue
            
            if batch_images:
                batch_tensor = torch.stack(batch_images).to(device)
                feats = model.encode_image(batch_tensor)
                feats = F.normalize(feats, dim=-1)
                features_list.append(feats.cpu())
                valid_paths.extend(batch_valid)
    
    if features_list:
        return torch.cat(features_list, dim=0), valid_paths
    return None, []


def compute_similarity_scores(
    query_feature: torch.Tensor,
    gallery_features: torch.Tensor
) -> torch.Tensor:
    """
    Compute cosine similarity scores between query and gallery features.
    
    Args:
        query_feature: (D,) query feature vector
        gallery_features: (N, D) gallery feature matrix
    
    Returns:
        (N,) similarity scores
    """
    # Ensure both are normalized
    query_feature = F.normalize(query_feature, dim=-1)
    gallery_features = F.normalize(gallery_features, dim=-1)
    
    # Compute cosine similarity
    similarities = (query_feature @ gallery_features.T).squeeze(0)
    
    return similarities


def get_top_k_results(
    similarities: torch.Tensor,
    gallery_paths: List[str],
    top_k: int = 10
) -> List[Dict]:
    """
    Get top-k retrieval results.
    
    Args:
        similarities: (N,) similarity scores
        gallery_paths: List of gallery image paths
        top_k: Number of top results to return
    
    Returns:
        List of dictionaries with 'path', 'score', 'rank'
    """
    top_k = min(top_k, len(similarities))
    top_k_values, top_k_indices = torch.topk(similarities, k=top_k)
    
    results = []
    for rank, (idx, score) in enumerate(zip(top_k_indices, top_k_values), 1):
        results.append({
            'rank': rank,
            'path': gallery_paths[idx],
            'score': score.item(),
            'index': idx.item()
        })
    
    return results
