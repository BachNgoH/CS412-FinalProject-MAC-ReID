"""
RSTPReid Augmented Dataset for MAC-ReID training.
Extends the base RSTPReid with augmented captions and attributes.
"""
import os.path as op
from typing import List, Dict, Optional
import json

from utils.iotools import read_json
from .bases import BaseDataset


# Attribute vocabulary for classification heads
ATTRIBUTE_VOCAB = {
    "gender": ["male", "female", "unknown"],
    "upper_color": ["black", "white", "red", "blue", "green", "yellow", "gray", "brown", "purple", "pink", "orange", "navy", "unknown"],
    "upper_type": ["shirt", "t-shirt", "jacket", "coat", "sweater", "hoodie", "dress", "unknown"],
    "lower_color": ["black", "white", "red", "blue", "green", "yellow", "gray", "brown", "navy", "khaki", "unknown"],
    "lower_type": ["pants", "jeans", "shorts", "skirt", "trousers", "unknown"],
    "hair": ["short", "long", "bald", "unknown"],
}

# Number of classes per attribute
ATTRIBUTE_NUM_CLASSES = {k: len(v) for k, v in ATTRIBUTE_VOCAB.items()}


def normalize_attribute_value(attr_name: str, value) -> int:
    """Convert attribute string value to class index."""
    # Handle None or empty
    if value is None or value == "":
        return len(ATTRIBUTE_VOCAB.get(attr_name, ["unknown"])) - 1

    # Handle list values (like accessories) - skip these for now
    if isinstance(value, list):
        return len(ATTRIBUTE_VOCAB.get(attr_name, ["unknown"])) - 1

    # Handle non-string values
    if not isinstance(value, str):
        value = str(value)

    vocab = ATTRIBUTE_VOCAB.get(attr_name, [])
    if not vocab:
        return 0

    value_lower = value.lower().strip()

    # Try exact match first
    if value_lower in vocab:
        return vocab.index(value_lower)

    # Try partial match
    for i, v in enumerate(vocab):
        if v in value_lower or value_lower in v:
            return i

    # Default to unknown (last index)
    return len(vocab) - 1


class RSTPReidAugmented(BaseDataset):
    """
    RSTPReid with LLM-augmented captions and attribute labels.

    Extends the base RSTPReid dataset with:
    - Augmented captions from text model
    - Augmented captions from VLM (for subset)
    - Attribute labels (text-only, VLM, or fused)
    """
    dataset_dir = 'RSTPReid'

    def __init__(self, root='', verbose=True, use_augmented=True, augmented_dir='RSTPReid_augmented'):
        super(RSTPReidAugmented, self).__init__()
        self.dataset_dir = op.join(root, self.dataset_dir)
        self.img_dir = op.join(self.dataset_dir, 'imgs/')

        # Original annotations
        self.anno_path = op.join(self.dataset_dir, 'data_captions.json')

        # Augmented data
        self.use_augmented = use_augmented
        self.augmented_dir = op.join(root, augmented_dir)
        self.augmented_path = op.join(self.augmented_dir, 'data_captions_augmented.json')
        self.attributes_path = op.join(self.augmented_dir, 'attributes.json')

        self._check_before_run()

        # Load augmented data if available
        self.augmented_data = {}
        self.attributes_data = {}
        if use_augmented and op.exists(self.augmented_path):
            self._load_augmented_data()

        # Process annotations
        self.train_annos, self.test_annos, self.val_annos = self._split_anno(self.anno_path)

        self.train, self.train_id_container = self._process_anno(self.train_annos, training=True)
        self.test, self.test_id_container = self._process_anno(self.test_annos)
        self.val, self.val_id_container = self._process_anno(self.val_annos)

        if verbose:
            self.logger.info("=> RSTPReid Augmented Dataset loaded")
            self.logger.info(f"   Augmented samples: {len(self.augmented_data)}")
            self.logger.info(f"   Samples with attributes: {len(self.attributes_data)}")
            self.show_dataset_info()

    def _load_augmented_data(self):
        """Load augmented captions and attributes."""
        # Load augmented captions
        if op.exists(self.augmented_path):
            with open(self.augmented_path, 'r') as f:
                augmented_list = json.load(f)
            for item in augmented_list:
                # Key by (id, img_path) to match with original
                key = item['id']
                self.augmented_data[key] = item

        # Load attributes
        if op.exists(self.attributes_path):
            with open(self.attributes_path, 'r') as f:
                attributes_list = json.load(f)
            for item in attributes_list:
                key = item['id']
                self.attributes_data[key] = item['attributes']

    def _split_anno(self, anno_path: str):
        train_annos, test_annos, val_annos = [], [], []
        annos = read_json(anno_path)
        for anno in annos:
            if anno['split'] == 'train':
                train_annos.append(anno)
            elif anno['split'] == 'test':
                test_annos.append(anno)
            else:
                val_annos.append(anno)
        return train_annos, test_annos, val_annos

    def _get_attribute_labels(self, pid: int) -> Dict[str, int]:
        """Get attribute class indices for a sample."""
        attrs = self.attributes_data.get(pid, {})
        # Handle case where attrs is not a dict
        if not isinstance(attrs, dict):
            attrs = {}
        labels = {}
        for attr_name in ATTRIBUTE_VOCAB.keys():
            value = attrs.get(attr_name, "unknown")
            labels[attr_name] = normalize_attribute_value(attr_name, value)
        return labels

    def _get_attribute_confidence(self, pid: int) -> float:
        """Get attribute confidence score for a sample."""
        attrs = self.attributes_data.get(pid, {})
        if not isinstance(attrs, dict):
            return 0.7
        return float(attrs.get('confidence', 0.7))

    def _process_anno(self, annos: List[dict], training=False):
        pid_container = set()
        if training:
            dataset = []
            image_id = 0
            for anno in annos:
                pid = int(anno['id'])
                pid_container.add(pid)
                img_path = op.join(self.img_dir, anno['img_path'])

                # Get captions (original + augmented if available)
                captions = anno['captions'].copy()

                # Add augmented captions if available
                if self.use_augmented and pid in self.augmented_data:
                    aug_data = self.augmented_data[pid]
                    # Add augmented captions (up to 2 extra)
                    aug_captions = aug_data.get('captions', [])
                    num_original = aug_data.get('num_original', len(anno['captions']))
                    # Only add the augmented ones (skip original)
                    for cap in aug_captions[num_original:num_original+2]:
                        if isinstance(cap, str) and len(cap) > 10:
                            captions.append(cap)

                # Get attribute labels
                attr_labels = self._get_attribute_labels(pid)
                attr_confidence = self._get_attribute_confidence(pid)

                for caption in captions:
                    dataset.append({
                        'pid': pid,
                        'image_id': image_id,
                        'img_path': img_path,
                        'caption': caption,
                        'attributes': attr_labels,
                        'attr_confidence': attr_confidence
                    })
                image_id += 1

            for idx, pid in enumerate(sorted(pid_container)):
                # Note: PIDs may not be continuous after augmentation
                pass

            return dataset, pid_container
        else:
            dataset = {}
            img_paths = []
            captions = []
            image_pids = []
            caption_pids = []
            for anno in annos:
                pid = int(anno['id'])
                pid_container.add(pid)
                img_path = op.join(self.img_dir, anno['img_path'])
                img_paths.append(img_path)
                image_pids.append(pid)
                caption_list = anno['captions']
                for caption in caption_list:
                    captions.append(caption)
                    caption_pids.append(pid)
            dataset = {
                "image_pids": image_pids,
                "img_paths": img_paths,
                "caption_pids": caption_pids,
                "captions": captions
            }
            return dataset, pid_container

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not op.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not op.exists(self.img_dir):
            raise RuntimeError("'{}' is not available".format(self.img_dir))
        if not op.exists(self.anno_path):
            raise RuntimeError("'{}' is not available".format(self.anno_path))


# Export attribute info for model building
def get_attribute_info():
    """Get attribute vocabulary and number of classes."""
    return ATTRIBUTE_VOCAB, ATTRIBUTE_NUM_CLASSES
