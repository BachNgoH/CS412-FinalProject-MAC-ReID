"""
Generate augmented dataset for MAC-ReID training.
- Text augmentation for ALL samples (cheap)
- VLM augmentation for SUBSET (~15%) (expensive but accurate)
- Outputs IRRA-compatible format with attribute labels
"""

import os
import json
import base64
import asyncio
import aiohttp
import time
import random
from pathlib import Path
from datetime import timedelta
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import re

# ============================================================================
# Configuration
# ============================================================================

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key] = value

OPENROUTER_API_KEY = os.getenv("OPENROUTE_API_KEY") or os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

TEXT_MODEL = "qwen/qwen-2.5-7b-instruct"
VISION_MODEL = "qwen/qwen3-vl-8b-instruct"

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "RSTPReid"
IMAGES_DIR = DATA_DIR / "imgs"
CAPTIONS_FILE = DATA_DIR / "data_captions.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "RSTPReid_augmented"

MAX_CONCURRENT = 10  # Increased for faster processing

# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class AttributeLabels:
    gender: str = "unknown"
    upper_color: str = "unknown"
    upper_type: str = "unknown"
    lower_color: str = "unknown"
    lower_type: str = "unknown"
    accessories: List[str] = None
    hair: str = "unknown"
    confidence: float = 0.7
    source: str = "text"  # "text", "vlm", "fused"

    def __post_init__(self):
        if self.accessories is None:
            self.accessories = []

    def to_dict(self):
        return asdict(self)


@dataclass
class AugmentedSample:
    id: int
    img_path: str
    original_captions: List[str]
    augmented_captions: List[Dict]  # {"text": str, "source": str, "style": str}
    attributes_text: Optional[Dict] = None
    attributes_vlm: Optional[Dict] = None
    attributes_fused: Optional[Dict] = None
    split: str = "train"

    def to_dict(self):
        return {
            "id": self.id,
            "img_path": self.img_path,
            "original_captions": self.original_captions,
            "augmented_captions": self.augmented_captions,
            "attributes_text": self.attributes_text,
            "attributes_vlm": self.attributes_vlm,
            "attributes_fused": self.attributes_fused,
            "split": self.split
        }

    def to_irra_format(self) -> List[Dict]:
        """Convert to IRRA-compatible format (multiple entries per image)."""
        # Combine original + augmented captions
        all_captions = self.original_captions.copy()
        for aug in self.augmented_captions:
            all_captions.append(aug["text"])

        return {
            "id": self.id,
            "img_path": self.img_path,
            "captions": all_captions,
            "split": self.split,
            # Extended fields for MAC-ReID
            "attributes": self.attributes_fused or self.attributes_text,
            "num_original": len(self.original_captions),
            "num_augmented": len(self.augmented_captions)
        }


# ============================================================================
# Prompts
# ============================================================================

TEXT_AUGMENT_PROMPT = """Rewrite this person description in 2 different styles, then extract attributes.

Original: "{caption}"

REPHRASE_CASUAL:
Write a casual 1-2 sentence description of this person here. Do not include JSON.

REPHRASE_DETAILED:
Write a detailed 2-3 sentence description of this person here. Do not include JSON.

ATTRIBUTES_JSON:
```json
{{
    "gender": "male/female/unknown",
    "upper_color": "color",
    "upper_type": "clothing type",
    "lower_color": "color",
    "lower_type": "clothing type",
    "accessories": ["list"],
    "hair": "description"
}}
```"""

VLM_AUGMENT_PROMPT = """Analyze this person image and provide:

DESCRIPTION 1 (casual):
[2-sentence casual description]

DESCRIPTION 2 (detailed):
[2-3 sentence detailed identification description]

ATTRIBUTES:
```json
{
    "gender": "male/female",
    "upper_color": "main color",
    "upper_type": "jacket/coat/shirt/t-shirt/sweater",
    "lower_color": "main color",
    "lower_type": "pants/jeans/shorts/skirt",
    "accessories": ["backpack", "handbag", "glasses", "hat", "none"],
    "hair": "short/long"
}
```"""


# ============================================================================
# API Functions
# ============================================================================

def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_json_from_response(text: str) -> Optional[Dict]:
    if not text:
        return None
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            json_str = json_match.group(0)
        else:
            return None
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def extract_rephrases_from_response(text: str) -> List[Dict]:
    """Extract rephrased captions from response."""
    rephrases = []
    if not text:
        return rephrases

    # Try to find REPHRASE/DESCRIPTION sections
    patterns = [
        (r'REPHRASE_CASUAL[:\s]*(.+?)(?=REPHRASE_DETAILED|ATTRIBUTES|$)', 'casual'),
        (r'REPHRASE_DETAILED[:\s]*(.+?)(?=ATTRIBUTES|$)', 'detailed'),
        (r'REPHRASE 1[^:]*:\s*(.+?)(?=REPHRASE 2|DESCRIPTION 2|ATTRIBUTES|$)', 'casual'),
        (r'REPHRASE 2[^:]*:\s*(.+?)(?=ATTRIBUTES|$)', 'detailed'),
        (r'DESCRIPTION 1[^:]*:\s*(.+?)(?=DESCRIPTION 2|ATTRIBUTES|$)', 'casual'),
        (r'DESCRIPTION 2[^:]*:\s*(.+?)(?=ATTRIBUTES|$)', 'detailed'),
    ]

    for pattern, style in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            caption = match.group(1).strip()
            # Clean up the caption
            caption = re.sub(r'\[.*?\]', '', caption).strip()
            caption = caption.replace('\n', ' ').strip()
            # Remove trailing ### markers
            caption = re.sub(r'\s*#{2,}\s*$', '', caption).strip()
            # Remove "Write a..." instruction remnants
            caption = re.sub(r'^Write a.*?here\.?\s*', '', caption, flags=re.IGNORECASE).strip()
            # Remove "Do not include JSON" remnants
            caption = re.sub(r'Do not include JSON\.?\s*', '', caption, flags=re.IGNORECASE).strip()

            # Filter out JSON-like content (sanity check)
            if caption and len(caption) > 20:
                # Skip if looks like JSON (contains attribute keys)
                if any(key in caption.lower() for key in ['"gender"', '"upper_color"', '"lower_color"', 'upper_type', 'lower_type']):
                    continue
                # Skip if contains JSON markers
                if caption.startswith('{') or caption.startswith('"') or '```' in caption:
                    continue
                # Skip if mostly special characters (less than 60% letters/spaces)
                alpha_ratio = sum(c.isalpha() or c.isspace() for c in caption) / len(caption)
                if alpha_ratio < 0.6:
                    continue
                # Skip if too many colons (likely JSON)
                if caption.count(':') > 3:
                    continue
                rephrases.append({"text": caption, "style": style})

    return rephrases


async def call_text_model(session: aiohttp.ClientSession, prompt: str,
                          semaphore: asyncio.Semaphore) -> Dict:
    async with semaphore:
        start_time = time.time()
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": TEXT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500,
            "temperature": 0.7,
        }
        try:
            async with session.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=60)
            ) as response:
                elapsed = time.time() - start_time
                if response.status != 200:
                    return {"error": await response.text(), "time": elapsed}
                result = await response.json()
                content = result["choices"][0]["message"]["content"]
                return {"content": content, "time": elapsed}
        except Exception as e:
            return {"error": str(e), "time": time.time() - start_time}


async def call_vlm_model(session: aiohttp.ClientSession, image_path: str,
                         prompt: str, semaphore: asyncio.Semaphore) -> Dict:
    async with semaphore:
        start_time = time.time()
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        image_data_url = f"data:image/jpeg;base64,{encode_image_to_base64(image_path)}"
        payload = {
            "model": VISION_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": prompt}
                ]
            }],
            "max_tokens": 500,
            "temperature": 0.7,
        }
        try:
            async with session.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=60)
            ) as response:
                elapsed = time.time() - start_time
                if response.status != 200:
                    return {"error": await response.text(), "time": elapsed}
                result = await response.json()
                content = result["choices"][0]["message"]["content"]
                return {"content": content, "time": elapsed}
        except Exception as e:
            return {"error": str(e), "time": time.time() - start_time}


# ============================================================================
# Attribute Fusion
# ============================================================================

# Learned reliability weights (will be refined during training)
ATTRIBUTE_RELIABILITY = {
    "gender": {"text": 0.6, "vlm": 0.4},
    "upper_color": {"text": 0.3, "vlm": 0.7},
    "upper_type": {"text": 0.5, "vlm": 0.5},
    "lower_color": {"text": 0.3, "vlm": 0.7},
    "lower_type": {"text": 0.5, "vlm": 0.5},
    "accessories": {"text": 0.4, "vlm": 0.6},
    "hair": {"text": 0.4, "vlm": 0.6},
}


def fuse_attributes(text_attrs: Dict, vlm_attrs: Dict) -> Dict:
    """Fuse text and VLM attributes with confidence scores."""
    # Handle None or invalid types
    if not isinstance(text_attrs, dict):
        text_attrs = None
    if not isinstance(vlm_attrs, dict):
        vlm_attrs = None

    if not text_attrs and not vlm_attrs:
        return None

    if not vlm_attrs:
        return {**text_attrs, "confidence": 0.7, "source": "text_only"}

    if not text_attrs:
        return {**vlm_attrs, "confidence": 0.85, "source": "vlm_only"}

    fused = {}
    confidence_scores = []

    for attr in ["gender", "upper_color", "upper_type", "lower_color", "lower_type", "hair"]:
        text_val = text_attrs.get(attr, "unknown")
        vlm_val = vlm_attrs.get(attr, "unknown")

        if text_val == vlm_val:
            fused[attr] = text_val
            confidence_scores.append(0.95)
        elif text_val == "unknown":
            fused[attr] = vlm_val
            confidence_scores.append(0.8)
        elif vlm_val == "unknown":
            fused[attr] = text_val
            confidence_scores.append(0.7)
        else:
            # Disagreement - use weighted fusion based on attribute type
            w_text = ATTRIBUTE_RELIABILITY.get(attr, {}).get("text", 0.5)
            w_vlm = ATTRIBUTE_RELIABILITY.get(attr, {}).get("vlm", 0.5)
            # For now, pick the one with higher weight
            fused[attr] = vlm_val if w_vlm > w_text else text_val
            confidence_scores.append(0.5)  # Low confidence for disagreement

    # Handle accessories (list)
    text_acc = set(text_attrs.get("accessories", []))
    vlm_acc = set(vlm_attrs.get("accessories", []))
    fused["accessories"] = list(text_acc | vlm_acc)

    fused["confidence"] = sum(confidence_scores) / len(confidence_scores)
    fused["source"] = "fused"

    return fused


# ============================================================================
# Dataset Generation
# ============================================================================

def load_original_data(limit: Optional[int] = None) -> List[Dict]:
    """Load original RSTPReid data."""
    with open(CAPTIONS_FILE, 'r') as f:
        data = json.load(f)

    # Group by image (not by caption)
    seen = set()
    samples = []
    for item in data:
        key = (item['id'], item['img_path'])
        if key not in seen:
            seen.add(key)
            samples.append(item)
            if limit and len(samples) >= limit:
                break

    return samples


async def process_sample_text_only(session: aiohttp.ClientSession,
                                   sample: Dict, semaphore: asyncio.Semaphore,
                                   idx: int) -> AugmentedSample:
    """Process a single sample with text-only augmentation."""
    original_caption = sample['captions'][0]
    prompt = TEXT_AUGMENT_PROMPT.format(caption=original_caption)

    result = await call_text_model(session, prompt, semaphore)

    augmented_captions = []
    attributes_text = None

    if "content" in result:
        rephrases = extract_rephrases_from_response(result["content"])
        for r in rephrases:
            augmented_captions.append({
                "text": r["text"],
                "source": "text_model",
                "style": r["style"]
            })
        attributes_text = extract_json_from_response(result["content"])

    return AugmentedSample(
        id=sample['id'],
        img_path=sample['img_path'],
        original_captions=sample['captions'],
        augmented_captions=augmented_captions,
        attributes_text=attributes_text,
        split=sample['split']
    )


async def process_sample_with_vlm(session: aiohttp.ClientSession,
                                  sample: AugmentedSample, img_dir: Path,
                                  semaphore: asyncio.Semaphore) -> AugmentedSample:
    """Add VLM augmentation to an existing sample."""
    img_path = str(img_dir / sample.img_path)

    result = await call_vlm_model(session, img_path, VLM_AUGMENT_PROMPT, semaphore)

    if "content" in result:
        rephrases = extract_rephrases_from_response(result["content"])
        for r in rephrases:
            sample.augmented_captions.append({
                "text": r["text"],
                "source": "vlm_model",
                "style": r["style"]
            })
        sample.attributes_vlm = extract_json_from_response(result["content"])

        # Fuse attributes
        sample.attributes_fused = fuse_attributes(
            sample.attributes_text, sample.attributes_vlm
        )

    return sample


CHECKPOINT_FILE = OUTPUT_DIR / "checkpoint.json"

def load_checkpoint() -> Dict:
    """Load checkpoint if exists."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"completed_ids": [], "results": []}

def save_checkpoint(completed_ids: List[int], results: List[Dict]):
    """Save checkpoint periodically."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump({"completed_ids": completed_ids, "results": results}, f)


async def generate_dataset(n_samples: int = None, vlm_ratio: float = 0.15):
    """Generate augmented dataset."""
    n_display = n_samples if n_samples else "ALL"
    print("=" * 70)
    print(f"GENERATING AUGMENTED DATASET ({n_display} samples)")
    print("=" * 70)

    # Load data
    print(f"\nLoading original data...")
    original_data = load_original_data(limit=n_samples)
    train_samples = [s for s in original_data if s['split'] == 'train']
    print(f"Loaded {len(train_samples)} training samples")

    # Select VLM subset
    n_vlm = int(len(train_samples) * vlm_ratio)
    vlm_indices = set(random.sample(range(len(train_samples)), n_vlm))
    print(f"Will use VLM for {n_vlm} samples ({vlm_ratio*100:.0f}%)")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    results = []
    text_times = []
    vlm_times = []

    async with aiohttp.ClientSession() as session:
        # Phase 1: Text augmentation for ALL samples
        print(f"\n[Phase 1] Text augmentation for {len(train_samples)} samples...")
        text_start = time.time()

        tasks = [
            process_sample_text_only(session, s, semaphore, i)
            for i, s in enumerate(train_samples)
        ]

        for i, coro in enumerate(asyncio.as_completed(tasks)):
            result = await coro
            results.append(result)
            # Progress reporting
            if (i + 1) % 100 == 0 or i == len(tasks) - 1:
                elapsed = time.time() - text_start
                rate = (i + 1) / elapsed
                remaining = (len(tasks) - i - 1) / rate if rate > 0 else 0
                print(f"  Processed {i+1}/{len(tasks)} samples "
                      f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")
            # Save checkpoint every 500 samples
            if (i + 1) % 500 == 0:
                save_checkpoint([r.id for r in results], [r.to_dict() for r in results])
                print(f"  [Checkpoint saved at {i+1} samples]")

        text_total = time.time() - text_start
        text_times.append(text_total)
        print(f"  Text phase: {text_total:.1f}s ({text_total/len(train_samples):.2f}s/sample)")

        # Phase 2: VLM augmentation for SUBSET
        print(f"\n[Phase 2] VLM augmentation for {n_vlm} samples...")
        vlm_start = time.time()

        vlm_tasks = []
        for i, sample in enumerate(results):
            if i in vlm_indices:
                vlm_tasks.append((i, process_sample_with_vlm(
                    session, sample, IMAGES_DIR, semaphore
                )))

        for j, (i, coro) in enumerate(vlm_tasks):
            results[i] = await coro
            if (j + 1) % 5 == 0 or j == len(vlm_tasks) - 1:
                print(f"  Processed {j+1}/{len(vlm_tasks)} VLM samples")

        vlm_total = time.time() - vlm_start
        vlm_times.append(vlm_total)
        if n_vlm > 0:
            print(f"  VLM phase: {vlm_total:.1f}s ({vlm_total/n_vlm:.2f}s/sample)")

    return results, text_total, vlm_total, n_vlm


def save_dataset(samples: List[AugmentedSample], output_dir: Path):
    """Save augmented dataset in multiple formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Format 1: Full augmented data (for analysis)
    full_data = [s.to_dict() for s in samples]
    with open(output_dir / "augmented_full.json", 'w') as f:
        json.dump(full_data, f, indent=2)

    # Format 2: IRRA-compatible format
    irra_data = [s.to_irra_format() for s in samples]
    with open(output_dir / "data_captions_augmented.json", 'w') as f:
        json.dump(irra_data, f, indent=2)

    # Format 3: Attributes only (for attribute head training)
    attributes_data = []
    for s in samples:
        if s.attributes_fused or s.attributes_text:
            attributes_data.append({
                "id": s.id,
                "img_path": s.img_path,
                "attributes": s.attributes_fused or s.attributes_text
            })
    with open(output_dir / "attributes.json", 'w') as f:
        json.dump(attributes_data, f, indent=2)

    print(f"\nSaved to {output_dir}:")
    print(f"  - augmented_full.json ({len(full_data)} samples)")
    print(f"  - data_captions_augmented.json (IRRA format)")
    print(f"  - attributes.json ({len(attributes_data)} with attributes)")


def print_statistics(samples: List[AugmentedSample], text_time: float,
                     vlm_time: float, n_vlm: int):
    """Print dataset statistics and time estimates."""
    total_original = sum(len(s.original_captions) for s in samples)
    total_augmented = sum(len(s.augmented_captions) for s in samples)
    total_captions = total_original + total_augmented

    n_text_attrs = sum(1 for s in samples if s.attributes_text)
    n_vlm_attrs = sum(1 for s in samples if s.attributes_vlm)
    n_fused = sum(1 for s in samples if s.attributes_fused)

    print("\n" + "=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)
    print(f"Samples processed:     {len(samples)}")
    print(f"Original captions:     {total_original}")
    print(f"Augmented captions:    {total_augmented}")
    print(f"Total captions:        {total_captions}")
    print(f"Captions per sample:   {total_captions / len(samples):.1f}")
    print(f"\nAttribute extraction:")
    print(f"  Text-only:           {n_text_attrs}")
    print(f"  VLM:                 {n_vlm_attrs}")
    print(f"  Fused:               {n_fused}")

    # Time estimates for full dataset
    TOTAL_TRAIN_IMAGES = 15000  # Approximate RSTPReid train size
    VLM_RATIO = 0.15

    text_per_sample = text_time / len(samples)
    vlm_per_sample = vlm_time / n_vlm if n_vlm > 0 else 0

    est_text_total = (TOTAL_TRAIN_IMAGES / MAX_CONCURRENT) * text_per_sample
    est_vlm_total = (TOTAL_TRAIN_IMAGES * VLM_RATIO / MAX_CONCURRENT) * vlm_per_sample

    print("\n" + "=" * 70)
    print("TIME ESTIMATES FOR FULL RSTPReid (~15,000 train images)")
    print("=" * 70)
    print(f"Text augmentation ({MAX_CONCURRENT} concurrent):")
    print(f"  Per sample: {text_per_sample:.2f}s")
    print(f"  Total:      {timedelta(seconds=int(est_text_total))}")
    print(f"\nVLM augmentation ({int(VLM_RATIO*100)}% subset, {MAX_CONCURRENT} concurrent):")
    print(f"  Per sample: {vlm_per_sample:.2f}s")
    print(f"  Total:      {timedelta(seconds=int(est_vlm_total))}")
    print(f"\nCombined:     {timedelta(seconds=int(est_text_total + est_vlm_total))}")

    # Cost estimates
    text_cost = 0.50  # ~$0.50 for text only
    vlm_cost = 2.0    # ~$2 for 15% VLM
    print(f"\nEstimated cost:")
    print(f"  Text augmentation: ~${text_cost:.2f}")
    print(f"  VLM augmentation:  ~${vlm_cost:.2f}")
    print(f"  Total:             ~${text_cost + vlm_cost:.2f}")


async def main():
    print("=" * 70)
    print("MAC-ReID DATASET GENERATOR")
    print("=" * 70)

    if not OPENROUTER_API_KEY:
        print("ERROR: API key not found!")
        return

    # Generate FULL dataset (set to None for all samples)
    N_SAMPLES = None  # Process all samples
    VLM_RATIO = 0.15

    samples, text_time, vlm_time, n_vlm = await generate_dataset(
        n_samples=N_SAMPLES, vlm_ratio=VLM_RATIO
    )

    # Save dataset
    save_dataset(samples, OUTPUT_DIR)

    # Print statistics
    print_statistics(samples, text_time, vlm_time, n_vlm)

    # Show sample output
    print("\n" + "=" * 70)
    print("SAMPLE OUTPUT")
    print("=" * 70)

    for i, s in enumerate(samples[:3]):
        print(f"\n--- Sample {i+1}: ID={s.id}, {s.img_path} ---")
        print(f"Original ({len(s.original_captions)}): {s.original_captions[0][:60]}...")
        print(f"Augmented ({len(s.augmented_captions)}):")
        for aug in s.augmented_captions[:2]:
            print(f"  [{aug['source']}] {aug['text'][:60]}...")
        if s.attributes_fused:
            print(f"Attributes (fused, conf={s.attributes_fused.get('confidence', 'N/A')}):")
            print(f"  gender: {s.attributes_fused.get('gender')}")
            print(f"  upper: {s.attributes_fused.get('upper_color')} {s.attributes_fused.get('upper_type')}")

    print("\n" + "=" * 70)
    print("GENERATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
