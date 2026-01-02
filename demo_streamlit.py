"""
MAC-ReID Streamlit Demo
========================
Interactive Text-to-Image Person Re-Identification Demo using MAC-ReID.

Run with:
    cd MAC-ReID
    streamlit run demo_streamlit.py
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
import os
import sys
from typing import List, Tuple
from easydict import EasyDict
from torchvision import transforms

# Add src to path
DEMO_ROOT = Path(__file__).parent
SRC_ROOT = DEMO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from model.mac_reid_phase12 import MACReIDPhase12
from utils.simple_tokenizer import SimpleTokenizer

# ============== Configuration ==============
DEFAULT_CONFIG = EasyDict({
    'pretrain_choice': 'ViT-B/16',
    'img_size': [384, 128],
    'stride_size': 16,
    'text_length': 77,
    'vocab_size': 49408,
    'temperature': 0.02,
    'loss_names': 'sdm+id+mlm+attr',
    'cmt_depth': 4,
    'attr_dropout': 0.1,
    'attr_loss_weight': 1.0,
    'attr_cons_weight': 0.5,
    'mlm_loss_weight': 1.0,
    'pga_weight': 0.5,
    'use_soft_attr': True,
    'id_loss_weight': 1.0,
    'fg_weight': 1.0,
})

# Pre-defined sample queries
SAMPLE_QUERIES = [
    "A man wearing a blue t-shirt and black pants",
    "A woman in a red dress with long hair",
    "Person with a backpack wearing casual clothes",
    "Man in a white shirt and jeans walking",
    "Woman wearing a yellow jacket and dark shorts",
    "Person with short hair in a gray hoodie",
    "Man carrying a bag wearing blue jeans",
    "Woman in a black top with a handbag",
]

# Image transforms
def get_transform(img_size=(384, 128)):
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                           std=[0.26862954, 0.26130258, 0.27577711])
    ])

# ============== Model Loading ==============
@st.cache_resource
def load_model(checkpoint_path: str, num_classes: int = 3701):
    """Load the MAC-ReID model from checkpoint."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = MACReIDPhase12(DEFAULT_CONFIG, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    state_dict = checkpoint.get('model', checkpoint)
    
    # Filter compatible keys
    model_state = model.state_dict()
    filtered_state = {}
    
    for k, v in state_dict.items():
        k_clean = k.replace('module.', '')
        if k_clean in model_state and v.shape == model_state[k_clean].shape:
            filtered_state[k_clean] = v
    
    model.load_state_dict(filtered_state, strict=False)
    model = model.to(device)
    model.eval()
    
    return model, device

@st.cache_resource
def load_tokenizer():
    """Load the CLIP tokenizer."""
    return SimpleTokenizer()

# ============== Gallery Functions ==============
def find_gallery_images(data_dir: str, max_images: int = 500) -> List[str]:
    """Find all images in the gallery directory."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    gallery_paths = []
    
    data_path = Path(data_dir)
    if data_path.exists():
        for ext in extensions:
            gallery_paths.extend([str(p) for p in data_path.rglob(f'*{ext}')])
            gallery_paths.extend([str(p) for p in data_path.rglob(f'*{ext.upper()}')])
    
    return sorted(set(gallery_paths))[:max_images]

def load_image(image_path: str, transform) -> torch.Tensor:
    """Load and preprocess an image."""
    try:
        img = Image.open(image_path).convert('RGB')
        return transform(img)
    except Exception:
        return None

def extract_gallery_features(model, gallery_paths: List[str], device, batch_size: int = 16):
    """Extract features for all gallery images."""
    transform = get_transform()
    features_list = []
    valid_paths = []
    
    progress_bar = st.progress(0)
    status = st.empty()
    
    for i in range(0, len(gallery_paths), batch_size):
        batch_paths = gallery_paths[i:i + batch_size]
        batch_imgs = []
        batch_valid = []
        
        for path in batch_paths:
            img = load_image(path, transform)
            if img is not None:
                batch_imgs.append(img)
                batch_valid.append(path)
        
        if batch_imgs:
            batch_tensor = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                feats = model.encode_image(batch_tensor)
                feats = F.normalize(feats, dim=-1)
            features_list.append(feats.cpu())
            valid_paths.extend(batch_valid)
        
        progress_bar.progress(min((i + batch_size) / len(gallery_paths), 1.0))
        status.text(f"Processing: {min(i + batch_size, len(gallery_paths))}/{len(gallery_paths)}")
    
    progress_bar.empty()
    status.empty()
    
    if features_list:
        return torch.cat(features_list, dim=0), valid_paths
    return None, []

def encode_text(model, tokenizer, text: str, device) -> torch.Tensor:
    """Encode text query to feature vector."""
    sot = tokenizer.encoder["<|startoftext|>"]
    eot = tokenizer.encoder["
