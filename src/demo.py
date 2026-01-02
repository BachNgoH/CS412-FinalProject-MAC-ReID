#!/usr/bin/env python3
"""
IRRA Text-to-Image Person Re-ID Demo Script
============================================

This script provides a simple API for text-based person retrieval using IRRA.

Usage:
    python demo.py --config path/to/configs.yaml --query "person in red jacket"

Or use as a module:
    from demo import IRRADemo
    demo = IRRADemo(checkpoint_dir='path/to/checkpoint')
    results = demo.search("person in red jacket", top_k=5)
"""

import os
import sys
import argparse
import yaml
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np
from easydict import EasyDict
from PIL import Image
import matplotlib.pyplot as plt
import textwrap

# Add IRRA to path
IRRA_ROOT = Path(__file__).parent
sys.path.insert(0, str(IRRA_ROOT))

from model import build_model
from irra_datasets import build_dataloader
from utils.simple_tokenizer import SimpleTokenizer
from utils.metrics import Evaluator


class IRRADemo:
    """
    IRRA Text-to-Image Person Retrieval Demo Class

    Example:
        >>> demo = IRRADemo(checkpoint_dir='logs/RSTPReid/checkpoint')
        >>> results = demo.search("person wearing blue shirt", top_k=5)
        >>> demo.visualize_results("person wearing blue shirt", results)
    """

    def __init__(
        self,
        checkpoint_dir: str,
        config_file: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize IRRA demo.

        Args:
            checkpoint_dir: Directory containing best.pth and configs.yaml
            config_file: Optional path to config file (default: checkpoint_dir/configs.yaml)
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
        """
        self.checkpoint_dir = Path(checkpoint_dir)

        # Load config
        if config_file is None:
            config_file = self.checkpoint_dir / 'configs.yaml'

        with open(config_file, 'r') as f:
            self.args = EasyDict(yaml.full_load(f))

        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # Initialize tokenizer
        self.tokenizer = SimpleTokenizer()

        # Load model
        self._load_model()

        # Placeholders for gallery features
        self.img_feats = None
        self.img_pids = None
        self.img_paths = None
        self.gallery_loaded = False

    def _load_model(self):
        """Load pretrained model from checkpoint."""
        print(f"Loading model from {self.checkpoint_dir}...")

        # Build dataloader to get num_classes
        _, val_img_loader, val_txt_loader, num_classes = build_dataloader(self.args)
        self.val_img_loader = val_img_loader
        self.val_txt_loader = val_txt_loader
        self.num_classes = num_classes

        # Build model
        self.model = build_model(self.args, num_classes)

        # Load checkpoint
        checkpoint_path = self.checkpoint_dir / 'best.pth'
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model'])

        # Move to device and set eval mode
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"✓ Model loaded (epoch {checkpoint.get('epoch', 'unknown')})")
        print(f"  Dataset: {self.args.dataset_name}")
        print(f"  Num classes: {num_classes}")

    def extract_gallery_features(self):
        """Extract and cache image features from the gallery."""
        if self.gallery_loaded:
            print("Gallery features already loaded.")
            return

        print("Extracting gallery features...")

        img_feats_list = []
        img_pids_list = []
        img_paths_list = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_img_loader):
                if batch_idx % 10 == 0:
                    print(f"  Processing batch {batch_idx}/{len(self.val_img_loader)}")

                # ImageDataset returns (pids, images) tuple
                pids, images = batch
                images = images.to(self.device)

                # Get image paths from dataset directly
                batch_size = self.args.test_batch_size if hasattr(self.args, 'test_batch_size') else 64
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(self.val_img_loader.dataset))
                paths = [self.val_img_loader.dataset.img_paths[i] for i in range(start_idx, end_idx)]

                # Extract features
                feats = self.model.encode_image(images)
                feats = feats / feats.norm(dim=-1, keepdim=True)  # L2 normalize

                img_feats_list.append(feats.cpu())
                img_pids_list.extend(pids.tolist())
                img_paths_list.extend(paths)

        # Concatenate all features
        self.img_feats = torch.cat(img_feats_list, dim=0)
        self.img_pids = np.array(img_pids_list)
        self.img_paths = img_paths_list
        self.gallery_loaded = True

        print(f"✓ Extracted features for {len(self.img_paths)} images")
        print(f"  Feature dimension: {self.img_feats.shape[1]}")

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        return_features: bool = False
    ) -> Dict:
        """
        Search for images matching the text query.

        Args:
            query_text: Natural language description
            top_k: Number of top results to return
            return_features: Whether to return feature vectors

        Returns:
            Dictionary with keys: indices, similarities, paths, pids, (features)
        """
        # Ensure gallery is loaded
        if not self.gallery_loaded:
            self.extract_gallery_features()

        # Tokenize and encode text with proper padding
        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]
        tokens = [sot_token] + self.tokenizer.encode(query_text) + [eot_token]

        # Pad to text_length (default 77)
        text_length = self.args.text_length if hasattr(self.args, 'text_length') else 77
        token_tensor = torch.zeros(text_length, dtype=torch.long)
        if len(tokens) > text_length:
            tokens = tokens[:text_length]
            tokens[-1] = eot_token
        token_tensor[:len(tokens)] = torch.tensor(tokens)

        text_input = token_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            text_feat = self.model.encode_text(text_input)
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

        # Compute similarities
        similarities = (text_feat.cpu() @ self.img_feats.T).squeeze(0)

        # Get top-k
        top_k = min(top_k, len(similarities))
        top_k_values, top_k_indices = torch.topk(similarities, k=top_k)

        results = {
            'indices': top_k_indices.tolist(),
            'similarities': top_k_values.tolist(),
            'paths': [self.img_paths[i] for i in top_k_indices],
            'pids': [self.img_pids[i] for i in top_k_indices],
        }

        if return_features:
            results['image_features'] = self.img_feats[top_k_indices]
            results['text_feature'] = text_feat.cpu()

        return results

    def visualize_results(
        self,
        query_text: str,
        results: Dict,
        max_display: int = 5,
        save_path: Optional[str] = None
    ):
        """
        Visualize query and retrieval results.

        Args:
            query_text: The query text
            results: Results from search()
            max_display: Maximum number of results to display
            save_path: Optional path to save the figure
        """
        n = min(len(results['paths']), max_display)

        fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 4))

        # Query text
        axes[0].axis('off')
        wrapped_text = textwrap.fill(query_text, width=20)
        axes[0].text(
            0.5, 0.5, f'Query:\\n\\n{wrapped_text}',
            ha='center', va='center', fontsize=12,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
        )
        axes[0].set_title('Text Query', fontsize=14, fontweight='bold')

        # Top-k results
        for i in range(n):
            img_path = results['paths'][i]
            similarity = results['similarities'][i]
            pid = results['pids'][i]

            try:
                img = Image.open(img_path).convert('RGB')
                axes[i + 1].imshow(img)
            except Exception as e:
                axes[i + 1].text(
                    0.5, 0.5, f'Error loading\\n{os.path.basename(img_path)}',
                    ha='center', va='center', fontsize=10
                )

            axes[i + 1].axis('off')
            axes[i + 1].set_title(
                f'Rank {i + 1}\\nSim: {similarity:.3f}\\nID: {pid}',
                fontsize=11
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {save_path}")

        plt.show()

    def evaluate(self) -> Dict:
        """
        Run full evaluation on test set.

        Returns:
            Dictionary with metrics: R1, R5, R10, mAP, mINP
        """
        print("Running evaluation on test set...")
        evaluator = Evaluator(self.val_img_loader, self.val_txt_loader)
        metrics = evaluator.eval(self.model)

        print("\\nEvaluation Results:")
        print(f"  Rank-1:  {metrics['R1']:.2f}%")
        print(f"  Rank-5:  {metrics['R5']:.2f}%")
        print(f"  Rank-10: {metrics['R10']:.2f}%")
        print(f"  mAP:     {metrics['mAP']:.2f}%")
        print(f"  mINP:    {metrics['mINP']:.2f}%")

        return metrics


def main():
    """Command-line interface for IRRA demo."""
    parser = argparse.ArgumentParser(description='IRRA Text-to-Image Person Re-ID Demo')
    parser.add_argument(
        '--checkpoint_dir',
        type=str,
        required=True,
        help='Path to checkpoint directory (contains best.pth and configs.yaml)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to config file (default: checkpoint_dir/configs.yaml)'
    )
    parser.add_argument(
        '--query',
        type=str,
        default=None,
        help='Text query for retrieval'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=5,
        help='Number of top results to retrieve (default: 5)'
    )
    parser.add_argument(
        '--save_fig',
        type=str,
        default=None,
        help='Path to save visualization figure'
    )
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Run full evaluation on test set'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Enter interactive mode for multiple queries'
    )

    args = parser.parse_args()

    # Initialize demo
    demo = IRRADemo(
        checkpoint_dir=args.checkpoint_dir,
        config_file=args.config
    )

    # Extract gallery features
    demo.extract_gallery_features()

    # Run evaluation if requested
    if args.evaluate:
        demo.evaluate()

    # Process query
    if args.query:
        print(f"\\nQuery: {args.query}")
        results = demo.search(args.query, top_k=args.top_k)

        print(f"\\nTop-{args.top_k} Results:")
        for i, (sim, pid) in enumerate(zip(results['similarities'], results['pids'])):
            print(f"  Rank {i+1}: Similarity={sim:.4f}, Person ID={pid}")

        demo.visualize_results(args.query, results, save_path=args.save_fig)

    # Interactive mode
    if args.interactive:
        print("\\n" + "="*60)
        print("Interactive Mode - Enter queries (type 'quit' to exit)")
        print("="*60)

        while True:
            try:
                query = input("\\nQuery: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                if not query:
                    continue

                results = demo.search(query, top_k=args.top_k)

                print(f"\\nTop-{args.top_k} Results:")
                for i, (sim, pid) in enumerate(zip(results['similarities'], results['pids'])):
                    print(f"  {i+1}. Similarity={sim:.4f}, ID={pid}")

                demo.visualize_results(query, results)

            except KeyboardInterrupt:
                print("\\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")

    print("\\nDemo completed.")


if __name__ == '__main__':
    main()
