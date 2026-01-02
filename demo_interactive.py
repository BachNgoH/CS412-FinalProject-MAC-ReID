"""
MAC-ReID Interactive Demo
==========================
Interactive Text-to-Image Person Re-Identification Demo using MAC-ReID.

Run with:
    cd MAC-ReID
    streamlit run demo_interactive.py
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
import os
import sys
import json
from typing import List, Tuple, Optional, Dict
from easydict import EasyDict
from torchvision import transforms
import pandas as pd
import plotly.graph_objects as go

# Add src to path
DEMO_ROOT = Path(__file__).parent
SRC_ROOT = DEMO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from model.mac_reid_phase12 import MACReIDPhase12
from utils.simple_tokenizer import SimpleTokenizer
from demo_utils import (
    predict_attributes,
    format_attribute_predictions,
    create_attribute_comparison_chart,
    create_attribute_table,
    extract_gallery_features_batch,
    compute_similarity_scores,
    get_top_k_results
)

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
    'use_soft_attr': False,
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
    "A person in dark clothing with a cap",
    "Man in business suit with briefcase",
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
    
    try:
        # Suppress the training message by temporarily redirecting stdout
        import io
        import contextlib
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            model = MACReIDPhase12(DEFAULT_CONFIG, num_classes=num_classes)
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        state_dict = checkpoint.get('model', checkpoint)
        
        # Filter compatible keys
        model_state = model.state_dict()
        filtered_state = {}
        
        for k, v in state_dict.items():
            k_clean = k.replace('module.', '')
            if k_clean in model_state:
                if v.shape == model_state[k_clean].shape:
                    filtered_state[k_clean] = v
                else:
                    st.warning(f"Skipping {k_clean}: shape mismatch {v.shape} vs {model_state[k_clean].shape}")
        
        model.load_state_dict(filtered_state, strict=False)
        model = model.to(device)
        model.eval()
        
        return model, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

@st.cache_resource
def load_tokenizer():
    """Load the CLIP tokenizer."""
    return SimpleTokenizer()

# ============== Gallery Functions ==============
def find_gallery_images(data_dir: str, max_images: int = 1000) -> List[str]:
    """Find all images in the gallery directory."""
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP'}
    gallery_paths = []
    
    data_path = Path(data_dir)
    if data_path.exists():
        for ext in extensions:
            gallery_paths.extend([str(p) for p in data_path.rglob(f'*{ext}')])
    
    return sorted(set(gallery_paths))[:max_images]

@st.cache_data
def extract_gallery_features_cached(_model, gallery_paths: List[str], _device, batch_size: int = 16):
    """Extract features for all gallery images with caching.
    
    Note: _model and _device are prefixed with underscore to exclude from cache key
    since they are unhashable objects. Cache is based on gallery_paths instead.
    """
    transform = get_transform()
    return extract_gallery_features_batch(_model, gallery_paths, transform, _device, batch_size)

def encode_text_query(model, tokenizer, text: str, device, text_length: int = 77) -> torch.Tensor:
    """Encode text query to feature vector."""
    sot = tokenizer.encoder["<|startoftext|>"]
    eot = tokenizer.encoder["<|endoftext|>"]
    tokens = [sot] + tokenizer.encode(text) + [eot]
    
    # Pad to text_length
    token_tensor = torch.zeros(text_length, dtype=torch.long)
    if len(tokens) > text_length:
        tokens = tokens[:text_length]
        tokens[-1] = eot
    token_tensor[:len(tokens)] = torch.tensor(tokens)
    
    text_input = token_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        text_feat = model.encode_text(text_input)
        text_feat = F.normalize(text_feat, dim=-1)
    
    return text_feat

# ============== UI Components ==============
def render_project_info():
    """Render project information panel."""
    st.sidebar.markdown("## 📋 About MAC-ReID")
    st.sidebar.markdown("""
    **MLLM-Augmented Cross-Modal Attribute-Consistent Person Re-Identification**
    
    A framework for text-based person re-identification that leverages:
    - **MLLM-Augmented Data**: Diverse caption generation
    - **Part-Guided Alignment (PGA)**: Fine-grained matching
    - **Attribute-Consistent Learning**: Cross-modal consistency
    
    **Results on RSTPReid:**
    - Rank-1: **59.20%** (+1.45% over baseline)
    - Rank-5: **81.15%**
    - Rank-10: **89.10%**
    - mAP: **47.64%**
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔗 Links")
    st.sidebar.markdown("[GitHub Repository](https://github.com/BachNgoH/CV-Final-Project)")

def render_configuration():
    """Render configuration sidebar."""
    st.sidebar.markdown("## ⚙️ Configuration")
    
    # Default checkpoint path
    default_checkpoint = "results/best_p12.pth"
    if not os.path.exists(default_checkpoint):
        # Try alternative locations
        alt_paths = [
            "../results/best_p12.pth",
            "logs/RSTPReid/mac_reid_pga/best.pth",
            "checkpoints/best_p12.pth"
        ]
        for alt_path in alt_paths:
            if os.path.exists(alt_path):
                default_checkpoint = alt_path
                break
        else:
            default_checkpoint = "results/best_p12.pth"  # Keep default even if doesn't exist
    
    checkpoint_path = st.sidebar.text_input(
        "Model Checkpoint Path",
        value=default_checkpoint,
        help="Path to the trained model checkpoint (.pth file)"
    )
    
    # Default gallery path (validation set)
    default_gallery = "data/RSTPReid/imgs"
    if not os.path.exists(default_gallery):
        # Try alternative locations
        alt_gallery_paths = [
            "../data/RSTPReid/imgs",
            "data/RSTPReid/imgs",
            "RSTPReid/imgs"
        ]
        for alt_path in alt_gallery_paths:
            if os.path.exists(alt_path):
                default_gallery = alt_path
                break
        else:
            default_gallery = "data/RSTPReid/imgs"  # Keep default even if doesn't exist
    
    gallery_path = st.sidebar.text_input(
        "Gallery Directory",
        value=default_gallery,
        help="Path to directory containing gallery images (validation set: data/RSTPReid/imgs)"
    )
    
    num_classes = st.sidebar.number_input(
        "Number of Classes",
        min_value=1,
        max_value=10000,
        value=3701,
        help="Number of person identities in the dataset"
    )
    
    top_k = st.sidebar.slider(
        "Top-K Results",
        min_value=1,
        max_value=50,
        value=10,
        help="Number of top results to display"
    )
    
    max_gallery_images = st.sidebar.number_input(
        "Max Gallery Images",
        min_value=1,
        max_value=5000,
        value=500,
        help="Maximum number of images to load from gallery"
    )
    
    return checkpoint_path, gallery_path, num_classes, top_k, max_gallery_images

# ============== Main Application ==============
def main():
    st.set_page_config(
        page_title="MAC-ReID Interactive Demo",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 MAC-ReID Interactive Demo")
    st.markdown("**Text-to-Image Person Re-Identification with Attribute Prediction**")
    
    # Sidebar
    render_project_info()
    checkpoint_path, gallery_path, num_classes, top_k, max_gallery_images = render_configuration()
    
    # Initialize session state
    if 'model' not in st.session_state:
        st.session_state.model = None
        st.session_state.device = None
        st.session_state.tokenizer = None
        st.session_state.gallery_features = None
        st.session_state.gallery_paths = []
        st.session_state.query_history = []
        st.session_state.current_query = ""
        st.session_state.last_query = None
        st.session_state.last_results = None
        st.session_state.last_query_feature = None
    
    # Load tokenizer
    if st.session_state.tokenizer is None:
        try:
            st.session_state.tokenizer = load_tokenizer()
        except Exception as e:
            st.error(f"Error loading tokenizer: {str(e)}")
            return
    
    # Model loading section
    st.markdown("## 1️⃣ Model Setup")
    
    if checkpoint_path:
        if os.path.exists(checkpoint_path):
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button("Load Model", type="primary"):
                    with st.spinner("Loading model (this may download CLIP weights on first run)..."):
                        model, device = load_model(checkpoint_path, num_classes)
                        if model is not None:
                            st.session_state.model = model
                            st.session_state.device = device
                            st.success(f"✅ Model loaded successfully on {device}")
                        else:
                            st.error("Failed to load model")
            with col2:
                st.metric("Checkpoint", "Ready" if os.path.exists(checkpoint_path) else "Not Found")
        else:
            st.warning(f"⚠️ Checkpoint not found: `{checkpoint_path}`\n\nPlease update the checkpoint path in the sidebar or ensure the file exists.")
    else:
        st.info("⚠️ Please provide a checkpoint path in the sidebar (default: `results/best_p12.pth`)")
    
    # Gallery loading section
    st.markdown("## 2️⃣ Gallery Setup")
    
    if st.session_state.model is None:
        st.warning("⚠️ Please load the model first")
    else:
        if gallery_path:
            if os.path.exists(gallery_path):
                col1, col2 = st.columns([3, 1])
                with col1:
                    if st.button("Load Gallery", type="primary"):
                        with st.spinner("Finding gallery images..."):
                            gallery_paths = find_gallery_images(gallery_path, max_gallery_images)
                            st.info(f"Found {len(gallery_paths)} images")
                            
                            if len(gallery_paths) > 0:
                                with st.spinner("Extracting gallery features (this may take a while)..."):
                                    progress_bar = st.progress(0)
                                    status_text = st.empty()
                                    
                                    features, valid_paths = extract_gallery_features_cached(
                                        st.session_state.model,
                                        gallery_paths,
                                        st.session_state.device,
                                        batch_size=16
                                    )
                                    
                                    if features is not None:
                                        st.session_state.gallery_features = features
                                        st.session_state.gallery_paths = valid_paths
                                        st.success(f"✅ Gallery loaded: {len(valid_paths)} images")
                                        
                                        # Show gallery statistics
                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            st.metric("Gallery Size", len(valid_paths))
                                        with col2:
                                            st.metric("Feature Dimension", features.shape[1])
                                        with col3:
                                            st.metric("Device", str(st.session_state.device))
                                    else:
                                        st.error("Failed to extract gallery features")
                                    
                                    progress_bar.empty()
                                    status_text.empty()
                            else:
                                st.warning("No images found in gallery directory")
                with col2:
                    if os.path.exists(gallery_path):
                        img_count = len(find_gallery_images(gallery_path, max_gallery_images))
                        st.metric("Images Found", img_count)
            else:
                st.warning(f"⚠️ Gallery directory not found: `{gallery_path}`\n\nDefault: `data/RSTPReid/imgs` (validation set)\n\nPlease update the gallery path in the sidebar or ensure the directory exists.")
        else:
            st.info("⚠️ Please provide a gallery directory path in the sidebar (default: `data/RSTPReid/imgs`)")
    
    # Query section
    st.markdown("## 3️⃣ Text Query")
    
    if st.session_state.model is None or st.session_state.gallery_features is None:
        st.warning("⚠️ Please load both model and gallery before searching")
    else:
        # Sample queries
        st.markdown("### Sample Queries")
        sample_cols = st.columns(5)
        auto_search_query = None
        
        # Initialize current_query if not exists
        if 'current_query' not in st.session_state:
            st.session_state.current_query = ""
        
        # Check if any sample button was clicked
        for i, query in enumerate(SAMPLE_QUERIES[:10]):
            col_idx = i % 5
            if sample_cols[col_idx].button(query[:40] + "...", key=f"sample_{i}"):
                auto_search_query = query
                st.session_state.current_query = query
        
        # Query input - use session state to preserve value
        # The value will be updated if a sample was clicked
        query_text = st.text_area(
            "Enter your text query:",
            value=st.session_state.current_query,
            height=100,
            help="Describe the person you want to find"
        )
        
        # Update session state with current text area value (but preserve sample query if it was just clicked)
        if auto_search_query:
            # Sample was clicked, use that value
            st.session_state.current_query = auto_search_query
            query_text = auto_search_query
        else:
            # User typed in text area, update session state
            if query_text != st.session_state.current_query:
                st.session_state.current_query = query_text
        
        # Use the query from sample button if it was clicked, otherwise use text area value
        search_query = auto_search_query if auto_search_query else query_text
        
        # Trigger search if sample query was clicked, or if search button was clicked
        search_triggered = (auto_search_query is not None) or st.button("🔍 Search", type="primary", use_container_width=True)
        
        if search_triggered:
            # Use search_query which is either from sample button or text area
            if not search_query.strip():
                st.warning("Please enter a query")
            else:
                try:
                    with st.spinner("Searching..."):
                        # Encode query
                        query_feature = encode_text_query(
                            st.session_state.model,
                            st.session_state.tokenizer,
                            search_query,
                            st.session_state.device
                        )
                        
                        # Compute similarities
                        similarities = compute_similarity_scores(
                            query_feature,
                            st.session_state.gallery_features
                        )
                        
                        # Get top-k results
                        results = get_top_k_results(
                            similarities,
                            st.session_state.gallery_paths,
                            top_k
                        )
                        
                        # Store in session state
                        st.session_state.last_query = search_query
                        st.session_state.last_results = results
                        st.session_state.last_query_feature = query_feature
                        st.session_state.current_query = search_query  # Preserve query text
                        
                        # Add to history
                        if search_query not in st.session_state.query_history:
                            st.session_state.query_history.append(search_query)
                        
                        st.success(f"✅ Found {len(results)} results!")
                except Exception as e:
                    st.error(f"Error during search: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Display results
        if 'last_results' in st.session_state and st.session_state.last_results:
            st.markdown("## 4️⃣ Retrieval Results")
            
            # Query display
            st.markdown(f"**Query:** {st.session_state.last_query}")
            
            # Results grid
            n_cols = 5
            n_rows = (len(st.session_state.last_results) + n_cols - 1) // n_cols
            
            for row in range(n_rows):
                cols = st.columns(n_cols)
                for col_idx in range(n_cols):
                    result_idx = row * n_cols + col_idx
                    if result_idx < len(st.session_state.last_results):
                        result = st.session_state.last_results[result_idx]
                        with cols[col_idx]:
                            try:
                                img = Image.open(result['path']).convert('RGB')
                                st.image(img, use_container_width=True)
                                st.caption(
                                    f"**Rank {result['rank']}**\n"
                                    f"Score: {result['score']:.3f}\n"
                                    f"{Path(result['path']).name}"
                                )
                            except Exception as e:
                                st.error(f"Error loading image: {str(e)}")
            
            # Attribute predictions
            st.markdown("## 5️⃣ Attribute Predictions")
            
            if hasattr(st.session_state.model, 'image_attr_head'):
                # Get top result for attribute prediction
                top_result = st.session_state.last_results[0]
                
                try:
                    # Load top image
                    top_img = Image.open(top_result['path']).convert('RGB')
                    transform = get_transform()
                    img_tensor = transform(top_img).unsqueeze(0).to(st.session_state.device)
                    
                    # Extract features
                    with torch.no_grad():
                        img_feat = st.session_state.model.encode_image(img_tensor)
                        text_feat = st.session_state.last_query_feature
                    
                    # Predict attributes
                    attr_predictions = predict_attributes(
                        st.session_state.model,
                        img_feat,
                        text_feat
                    )
                    
                    if attr_predictions:
                        # Format predictions
                        formatted = format_attribute_predictions(attr_predictions, batch_idx=0)
                        
                        # Display table
                        st.markdown("### Attribute Comparison Table")
                        attr_table = create_attribute_table(formatted)
                        df = pd.DataFrame(attr_table)
                        st.dataframe(df, use_container_width=True)
                        
                        # Display chart
                        st.markdown("### Attribute Comparison Chart")
                        fig = create_attribute_comparison_chart(formatted)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Export option
                        st.markdown("### Export Results")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Export as JSON
                            export_data = {
                                'query': st.session_state.last_query,
                                'results': [
                                    {
                                        'rank': r['rank'],
                                        'path': r['path'],
                                        'score': float(r['score'])
                                    }
                                    for r in st.session_state.last_results
                                ],
                                'attributes': formatted
                            }
                            json_str = json.dumps(export_data, indent=2)
                            st.download_button(
                                "Download Results (JSON)",
                                json_str,
                                file_name="mac_reid_results.json",
                                mime="application/json"
                            )
                        
                        with col2:
                            # Export as CSV
                            csv_str = df.to_csv(index=False)
                            st.download_button(
                                "Download Attributes (CSV)",
                                csv_str,
                                file_name="mac_reid_attributes.csv",
                                mime="text/csv"
                            )
                    else:
                        st.info("Attribute prediction not available")
                except Exception as e:
                    st.error(f"Error predicting attributes: {str(e)}")
            else:
                st.info("This model does not have attribute prediction heads")
            
            # Query history
            if st.session_state.query_history:
                with st.expander("📜 Query History"):
                    for i, hist_query in enumerate(reversed(st.session_state.query_history[-10:])):
                        if st.button(hist_query, key=f"hist_{i}", use_container_width=True):
                            st.session_state.last_query = hist_query
                            # Use rerun() for Streamlit >= 1.18.0, fallback to experimental_rerun()
                            if hasattr(st, 'rerun'):
                                st.rerun()
                            else:
                                st.experimental_rerun()

if __name__ == "__main__":
    main()
