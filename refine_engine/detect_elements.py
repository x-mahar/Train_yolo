from typing import List, Dict, Tuple
import pytesseract
import cv2
from PIL import Image
import numpy as np
import re
from typing import List, Dict, Tuple
import logging
from collections import Counter
import json
from difflib import SequenceMatcher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class EnhancedTextExtractor:
    def __init__(self):
        # Improved configuration
        self.min_confidence = 75  # Increased from 70
        self.min_text_length = 3  # Increased from 2
        self.merge_threshold = 1.5  # More conservative merging
        self.max_text_words = 4  # Maximum words in a single element+

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Enhanced image preprocessing"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # Improved contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(12, 12))
        enhanced = clahe.apply(gray)

        # Better denoising
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        return denoised

    def should_merge(self, a: Dict, b: Dict) -> bool:
        """Improved merging using both spatial and linguistic context"""
        # Spatial merging logic
        a_right = a['bbox'][2]
        b_left = b['bbox'][0]

        # Calculate vertical overlap percentage
        a_height = a['bbox'][3] - a['bbox'][1]
        b_height = b['bbox'][3] - b['bbox'][1]
        min_height = min(a_height, b_height)

        vertical_overlap = min(a['bbox'][3], b['bbox'][3]) - max(a['bbox'][1], b['bbox'][1])
        vertical_overlap_pct = vertical_overlap / min_height if min_height > 0 else 0

        # Calculate horizontal gap relative to average character width
        avg_char_width = (a_height + b_height) / 20
        horizontal_gap = (b_left - a_right) / avg_char_width if avg_char_width > 0 else float('inf')

        spatial_merge = (vertical_overlap_pct > 0.6) and (horizontal_gap < 3.0)

        if not spatial_merge:
            return False

        # Linguistic checks
        combined = f"{a['text']} {b['text']}"
        combined = self.correct_text(combined)

        if not self.is_valid_text(combined):
            return False

        return self.looks_like_phrase(combined) or spatial_merge


    def looks_like_phrase(self, text: str) -> bool:
        """Check if text follows common phrase patterns"""
        words = text.split()

        # Common patterns in UI/diagrams
        patterns = [
            r'^[A-Z][a-z]+(?:\s[A-Za-z]+)*$',  # Capitalized phrase
            r'^\w+\s\w+$',  # Simple two-word phrase
            r'^\w+\s(of|in|on|to|for)\s\w+$',  # Common prepositional phrases
            r'^[A-Z][a-z]+\s[A-Z][a-z]+$'  # Two capitalized words
        ]

        return any(re.match(pattern, text) for pattern in patterns)


    def consolidate_results(self, results: List[Dict]) -> List[Dict]:
        """Final consolidation of results to handle overlapping boxes"""
        consolidated = []

        # Sort by area (smaller boxes first)
        results.sort(key=lambda x: (x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1]))

        for result in results:
            text = result['text']

            # Check if this box is contained within another box
            contained = False
            for existing in consolidated:
                if (result['bbox'][0] >= existing['bbox'][0] and
                        result['bbox'][1] >= existing['bbox'][1] and
                        result['bbox'][2] <= existing['bbox'][2] and
                        result['bbox'][3] <= existing['bbox'][3]):
                    contained = True
                    break

            if not contained:
                consolidated.append(result)

        return consolidated


    def merge_text_elements(self, elements: List[Dict]) -> List[Dict]:
        """Improved merging with duplicate prevention"""
        if not elements:
            return []

        # Sort by Y then X coordinates
        sorted_elements = sorted(elements, key=lambda x: (x['bbox'][1], x['bbox'][0]))

        merged = []
        current_group = [sorted_elements[0]]

        for elem in sorted_elements[1:]:
            if self.should_merge(current_group[-1], elem):
                # Prevent duplicate merging
                if elem['text'] != current_group[-1]['text']:
                    current_group.append(elem)
            else:
                merged.append(self._merge_group(current_group))
                current_group = [elem]

        if current_group:
            merged.append(self._merge_group(current_group))

        return merged

    def _merge_group(self, group: List[Dict]) -> Dict:
        """Enhanced group merging"""
        if len(group) == 1:
            return group[0]

        # Combine text with smart spacing
        combined_text = ' '.join(dict.fromkeys(elem['text'] for elem in group))  # Remove duplicates

        # Calculate merged bounding box
        min_x = min(elem['bbox'][0] for elem in group)
        min_y = min(elem['bbox'][1] for elem in group)
        max_x = max(elem['bbox'][2] for elem in group)
        max_y = max(elem['bbox'][3] for elem in group)

        # Apply text corrections
        combined_text = self.correct_text(combined_text)

        return {
            'text': combined_text,
            'bbox': [min_x, min_y, max_x, max_y],
            'confidence': sum(elem['confidence'] for elem in group) / len(group),
            'is_merged': True,
            'merged_count': len(group)
        }

    def correct_text(self, text: str) -> str:
        """Generic text correction using linguistic patterns"""
        # Remove duplicate words (but preserve order)
        words = []
        for word in text.split():
            if not words or word.lower() != words[-1].lower():
                words.append(word)
        text = ' '.join(words)

        # Fix common OCR artifacts
        text = self.fix_ocr_artifacts(text)

        # Normalize spacing and special characters
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'([a-zA-Z])- ([a-zA-Z])', r'\1\2', text)  # Fix hyphenated words

        return text

    def fix_ocr_artifacts(self, text: str) -> str:
        """Fix common OCR errors generically"""
        # Fix character splits (like "w ord" -> "word")
        text = re.sub(r'(\w)\s(\w)', lambda m: m.group(1) + m.group(2)
        if len(m.group(1) + m.group(2)) <= 10 and
                      m.group(1).isalpha() and
                      m.group(2).isalpha()
                      else m.group(0), text)

        # Fix repeated characters (like "woord" -> "word")
        text = re.sub(r'(\w)\1{2,}', r'\1', text)  # Reduce 3+ repeats to 1

        # Fix common character confusions
        char_map = {
            r'[1|]': 'l',
            r'[0]': 'o',
            r'[5]': 's',
            r'[2]': 'z'
        }
        for pattern, replacement in char_map.items():
            text = re.sub(pattern, replacement, text)

        return text

    def is_valid_text(self, text: str) -> bool:
        """More flexible validation using linguistic heuristics"""
        words = text.split()

        # Basic checks
        if len(text) < self.min_text_length:
            return False
        if len(words) > self.max_text_words:
            return False

        # Check for nonsense OCR output
        if re.search(r'[^\w\s\-\'"]', text):  # Contains unusual characters
            return False
        if sum(c.isdigit() for c in text) > len(text) / 2:  # Mostly numbers
            return False

        # Check word shapes
        for word in words:
            if len(word) > 20:  # Unusually long word
                return False
            if re.search(r'([a-zA-Z])\1{3,}', word):  # 4+ repeating chars
                return False

        return True

    def extract_text(self, image_path: str) -> List[Dict]:
        """Optimized extraction pipeline"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        processed_img = self.preprocess_image(img)

        # Run OCR with optimized configurations
        configs = [
            '--psm 6 --oem 3 -c preserve_interword_spaces=1',
            '--psm 11 --oem 3'
        ]

        all_results = []
        for cfg in configs:
            data = pytesseract.image_to_data(
                Image.fromarray(processed_img),
                config=cfg,
                output_type=pytesseract.Output.DICT
            )

            for i in range(len(data['text'])):
                text = data['text'][i].strip()
                if not text:
                    continue

                try:
                    conf = int(data['conf'][i])
                    if conf < self.min_confidence:
                        continue
                except (ValueError, IndexError):
                    continue

                all_results.append({
                    'text': text,
                    'bbox': [
                        data['left'][i],
                        data['top'][i],
                        data['left'][i] + data['width'][i],
                        data['top'][i] + data['height'][i]
                    ],
                    'confidence': conf,
                    'config': cfg
                })

        # Merge results
        merged = self.merge_text_elements(all_results)
        consolidated = self.consolidate_results(merged)

        # Final filtering and correction
        final_results = []
        seen_texts = set()

        for elem in merged:
            corrected = self.correct_text(elem['text'])
            if (len(corrected) >= self.min_text_length and
                    corrected not in seen_texts and
                    self.is_valid_text(corrected)):
                elem['text'] = corrected
                final_results.append(elem)
                seen_texts.add(corrected)

        # Sort by reading order
        final_results.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))
        final_results = self.post_process_results(consolidated)

        return final_results

    def save_results(self, results: List[Dict], output_path: str):
        """Save cleaned results"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    def post_process_results(self, results: List[Dict]) -> List[Dict]:
        """Final cleanup of extracted text"""
        processed = []
        seen_texts = set()

        for item in results:
            text = self.correct_text(item['text'])

            # Skip duplicates and invalid text
            if (text not in seen_texts and
                    len(text) >= self.min_text_length and
                    self.is_valid_text(text)):
                item['text'] = text
                processed.append(item)
                seen_texts.add(text)

        return processed


if __name__ == "__main__":
    extractor = EnhancedTextExtractor()
    results = extractor.extract_text("multienhance.png")
    extractor.save_results(results, "extracted_text.json")

    print(f"Extracted {len(results)} text elements")
    for i, res in enumerate(results, 1):
        print(f"{i}. {res['text']} (confidence: {res['confidence']}%)")
