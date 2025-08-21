import cv2
import pytesseract
import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
import re
import json
import time
import logging
from statistics import median, mean
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class UnifiedTextExtractor:
    def __init__(self, tesseract_path: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        """Initialize the unified text extractor with optimized parameters"""
        # Set Tesseract path
        pytesseract.pytesseract.tesseract_cmd = tesseract_path

        # Core configuration parameters (optimized from both systems)
        self.min_confidence = 75
        self.max_text_length = 50
        self.min_text_length = 3
        self.max_text_words = 5
        self.overlap_threshold = 0.5
        self.similarity_threshold = 0.7
        self.merge_threshold = 1.5

        # LLM integration
        self.llm_enabled = False
        self._init_llm()

        # OCR configurations for maximum accuracy
        self.ocr_configs = [
            '--psm 3 --oem 3 -c preserve_interword_spaces=1',  # Default
            '--psm 6 --oem 3 -c preserve_interword_spaces=1',  # Single uniform block
            '--psm 11 --oem 3',  # Sparse text
            '--psm 8 --oem 3',  # Single word
            '--psm 13 --oem 3'  # Raw line
        ]

    def _init_llm(self):
        """Initialize LLM connection if available"""
        try:
            import ollama
            self.ollama = ollama
            self.llm_enabled = True
            logger.info("Ollama LLM initialized for text correction")
        except ImportError:
            logger.warning("Ollama not available - LLM corrections disabled")
            self.llm_enabled = False

    def preprocess_image(self, image: np.ndarray) -> List[Dict[str, np.ndarray]]:
        """Generate multiple preprocessing variants for maximum text detection"""
        variants = []

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # 1. Original grayscale
        variants.append({'name': 'original', 'image': gray})

        # 2. Enhanced contrast with CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(12, 12))
        enhanced = clahe.apply(gray)
        variants.append({'name': 'clahe_enhanced', 'image': enhanced})

        # 3. Denoised version
        denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
        variants.append({'name': 'denoised', 'image': denoised})

        # 4. Adaptive threshold
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        variants.append({'name': 'adaptive_thresh', 'image': adaptive})

        # 5. Otsu's threshold
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append({'name': 'otsu_thresh', 'image': otsu})

        # 6. Gaussian blur + threshold
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, blur_thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append({'name': 'gaussian_blur', 'image': blur_thresh})

        # 7. Edge enhancement
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        variants.append({'name': 'edge_enhanced', 'image': sharpened})

        # 8. Scale variants for small text
        for scale in [1.5, 2.0, 2.5]:
            scaled = cv2.resize(denoised, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            variants.append({'name': f'scaled_{scale}x', 'image': scaled})

        # 9. Morphological operations for better text separation
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
        variants.append({'name': 'morphological', 'image': morph})

        return variants

    def run_comprehensive_ocr(self, image: np.ndarray, variant_name: str) -> List[Dict]:
        """Run OCR with multiple configurations for maximum accuracy"""
        results = []

        for config in self.ocr_configs:
            try:
                # Run Tesseract with current configuration
                data = pytesseract.image_to_data(
                    Image.fromarray(image),
                    config=config,
                    output_type=pytesseract.Output.DICT
                )

                # Extract text elements
                for i in range(len(data['text'])):
                    text = data['text'][i].strip()
                    if not text:
                        continue

                    try:
                        conf = int(data['conf'][i])
                        if conf <= 0:  # Skip invalid confidence scores
                            continue
                    except (ValueError, IndexError):
                        continue

                    # Create result entry
                    result = {
                        'text': text,
                        'bbox': [
                            data['left'][i],
                            data['top'][i],
                            data['left'][i] + data['width'][i],
                            data['top'][i] + data['height'][i]
                        ],
                        'confidence': float(conf),
                        'variant': variant_name,
                        'config': config,
                        'word_level': True
                    }
                    results.append(result)

            except Exception as e:
                logger.warning(f"OCR failed for config {config} on {variant_name}: {str(e)}")
                continue

        return results

    def calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate Intersection over Union for bounding boxes"""
        x_left = max(box1[0], box2[0])
        y_top = max(box1[1], box2[1])
        x_right = min(box1[2], box2[2])
        y_bottom = min(box1[3], box2[3])

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        iou = intersection_area / float(box1_area + box2_area - intersection_area)
        return iou

    def text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using multiple methods"""
        text1_clean = text1.lower().strip()
        text2_clean = text2.lower().strip()

        # Sequence matcher similarity
        seq_sim = SequenceMatcher(None, text1_clean, text2_clean).ratio()

        # Character-level similarity
        chars1 = set(text1_clean)
        chars2 = set(text2_clean)
        if chars1 or chars2:
            char_sim = len(chars1 & chars2) / len(chars1 | chars2)
        else:
            char_sim = 0.0

        # Combined similarity score
        return (seq_sim * 0.7) + (char_sim * 0.3)

    def should_merge_advanced(self, item1: Dict, item2: Dict) -> bool:
        """Advanced merging logic combining spatial and linguistic analysis"""
        # Spatial analysis
        iou = self.calculate_iou(item1['bbox'], item2['bbox'])
        if iou > self.overlap_threshold:
            return True

        # Text similarity analysis
        text_sim = self.text_similarity(item1['text'], item2['text'])
        if text_sim > self.similarity_threshold:
            return True

        # Spatial proximity for phrase reconstruction
        a_right = item1['bbox'][2]
        b_left = item2['bbox'][0]

        # Calculate vertical overlap
        a_height = item1['bbox'][3] - item1['bbox'][1]
        b_height = item2['bbox'][3] - item2['bbox'][1]
        min_height = min(a_height, b_height)

        vertical_overlap = min(item1['bbox'][3], item2['bbox'][3]) - max(item1['bbox'][1], item2['bbox'][1])
        vertical_overlap_pct = vertical_overlap / min_height if min_height > 0 else 0

        # Calculate horizontal gap
        avg_char_width = (a_height + b_height) / 20
        horizontal_gap = (b_left - a_right) / avg_char_width if avg_char_width > 0 else float('inf')

        # Merge if spatially close and likely part of same phrase
        spatial_merge = (vertical_overlap_pct > 0.6) and (horizontal_gap < 3.0)

        if spatial_merge:
            # Check if combination makes linguistic sense
            combined = f"{item1['text']} {item2['text']}".strip()
            return self.is_valid_phrase(combined)

        return False

    def is_valid_phrase(self, text: str) -> bool:
        """Check if text looks like a valid phrase using linguistic patterns"""
        words = text.split()

        # Basic validation
        if len(words) > self.max_text_words:
            return False

        # Pattern matching for common phrases
        patterns = [
            r'^[A-Z][a-z]+(?:\s[A-Za-z]+)*$',  # Capitalized phrase
            r'^\w+\s\w+$',  # Simple two-word phrase
            r'^\w+\s(of|in|on|to|for|and|or|the|a|an)\s\w+$',  # Common prepositions
            r'^[A-Z][a-z]+\s[A-Z][a-z]+$'  # Two capitalized words
        ]

        return any(re.match(pattern, text) for pattern in patterns)

    def merge_detections_advanced(self, items: List[Dict]) -> Dict:
        """Advanced merging with confidence weighting and text optimization"""
        if len(items) == 1:
            return items[0]

        # Sort by confidence and select best text
        items_sorted = sorted(items, key=lambda x: x['confidence'], reverse=True)

        # Try to reconstruct proper phrase order
        items_spatial = sorted(items, key=lambda x: (x['bbox'][1], x['bbox'][0]))
        spatial_text = ' '.join(item['text'] for item in items_spatial)

        # Choose best text representation
        best_single_text = items_sorted[0]['text']

        final_text = spatial_text if self.is_valid_phrase(spatial_text) else best_single_text

        # Calculate combined bounding box
        x_min = min(item['bbox'][0] for item in items)
        y_min = min(item['bbox'][1] for item in items)
        x_max = max(item['bbox'][2] for item in items)
        y_max = max(item['bbox'][3] for item in items)

        # Weighted confidence calculation
        total_conf = sum(item['confidence'] for item in items)
        weighted_conf = total_conf / len(items)

        return {
            'text': self.clean_text_advanced(final_text),
            'bbox': [x_min, y_min, x_max, y_max],
            'confidence': weighted_conf,
            'variants': list(set(item.get('variant', 'unknown') for item in items)),
            'configs': list(set(item.get('config', 'unknown') for item in items)),
            'merged_count': len(items),
            'is_merged': True
        }

    def clean_text_advanced(self, text: str) -> str:
        """Advanced text cleaning with OCR error correction"""
        # Remove duplicate consecutive words
        words = []
        for word in text.split():
            if not words or word.lower() != words[-1].lower():
                words.append(word)
        text = ' '.join(words)

        # Fix common OCR character errors
        char_corrections = {
            '|': 'I',
            '1': 'l',
            '0': 'O',
            '5': 'S',
            '8': 'B',
            '’': "'",
            '‘': "'",
            '“': '"',
            '”': '"',
            'ﬂ': 'fl',
            'ﬁ': 'fi',
            'ﬀ': 'ff',
            'ﬃ': 'ffi'
        }

        for wrong, right in char_corrections.items():
            text = text.replace(wrong, right)

        # Fix character splits (e.g., "w ord" -> "word")
        text = re.sub(r'(\w)\s(\w)', lambda m: m.group(1) + m.group(2)
                     if len(m.group(1) + m.group(2)) <= 15 and
                        m.group(1).isalpha() and m.group(2).isalpha()
                     else m.group(0), text)

        # Fix repeated characters
        text = re.sub(r'(\w)\1{2,}', r'\1', text)

        # Normalize whitespace and punctuation
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'([a-zA-Z])- ([a-zA-Z])', r'\1\2', text)

        return text

    def is_valid_text_advanced(self, text: str) -> bool:
        """Advanced text validation with multiple criteria"""
        text = text.strip()

        # Length validation
        if not (self.min_text_length <= len(text) <= self.max_text_length):
            return False

        # Word count validation
        words = text.split()
        if len(words) > self.max_text_words:
            return False

        # Character composition analysis
        alpha_count = sum(c.isalpha() for c in text)
        digit_count = sum(c.isdigit() for c in text)
        total_chars = len(text.replace(' ', ''))

        if total_chars == 0:
            return False

        # Must have some alphabetic content
        if alpha_count == 0:
            return False

        # Reject if mostly non-alphanumeric
        alnum_ratio = (alpha_count + digit_count) / total_chars
        if alnum_ratio < 0.7:
            return False

        # Pattern-based rejection
        reject_patterns = [
            r'^[^\w\s]+$',  # Only special characters
            r'^[0-9\W]+$',  # Only numbers and symbols
            r'^(.)\1{3,}$', # Repeated single character
            r'^[A-Z]{5,}$'  # All caps long words (likely OCR errors)
        ]

        for pattern in reject_patterns:
            if re.match(pattern, text):
                return False

        return True

    def apply_llm_corrections(self, items: List[Dict]) -> List[Dict]:
        """Apply LLM corrections with batching and error handling"""
        if not self.llm_enabled or not items:
            return items

        try:
            # Process in small batches to avoid token limits
            batch_size = 3
            corrected_items = []

            for i in range(0, len(items), batch_size):
                batch = items[i:i + batch_size]
                batch_texts = [item['text'] for item in batch]

                try:
                    prompt = f"""Fix these OCR errors. Return ONLY corrected words in same order as JSON list:
Input: {json.dumps(batch_texts)}
Output:"""

                    response = self.ollama.generate(
                        model="mistral",
                        prompt=prompt,
                        format="json",
                        options={"temperature": 0.0, "num_ctx": 1024}
                    )

                    corrected_texts = json.loads(response['response'])

                    # Apply corrections
                    for item, corrected in zip(batch, corrected_texts):
                        if (corrected and 
                            corrected != item['text'] and 
                            self.is_valid_text_advanced(corrected)):
                            item['text'] = corrected
                            item['llm_corrected'] = True
                        corrected_items.append(item)

                    # Rate limiting
                    time.sleep(0.5)

                except Exception as e:
                    logger.warning(f"LLM batch correction failed: {str(e)}")
                    corrected_items.extend(batch)

            return corrected_items

        except Exception as e:
            logger.error(f"LLM correction failed: {str(e)}")
            return items

    def consolidate_overlapping_results(self, results: List[Dict]) -> List[Dict]:
        """Remove results that are completely contained within larger ones"""
        consolidated = []
        results_sorted = sorted(results, key=lambda x: (x['bbox'][2] - x['bbox'][0]) * (x['bbox'][3] - x['bbox'][1]))

        for result in results_sorted:
            is_contained = False

            for existing in consolidated:
                # Check if current result is contained within existing one
                if (result['bbox'][0] >= existing['bbox'][0] and
                    result['bbox'][1] >= existing['bbox'][1] and
                    result['bbox'][2] <= existing['bbox'][2] and
                    result['bbox'][3] <= existing['bbox'][3]):

                    # Only consider contained if text is similar or subset
                    text_sim = self.text_similarity(result['text'], existing['text'])
                    if text_sim > 0.5 or result['text'].lower() in existing['text'].lower():
                        is_contained = True
                        break

            if not is_contained:
                consolidated.append(result)

        return consolidated

    def extract_text(self, image_path: str) -> List[Dict]:
        """Main text extraction pipeline with maximum accuracy"""
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Failed to load image: {image_path}")

            logger.info(f"Processing image: {image_path}")

            # Generate preprocessing variants
            variants = self.preprocess_image(img)
            logger.info(f"Generated {len(variants)} preprocessing variants")

            # Run OCR on all variants with all configurations
            all_results = []
            for variant in variants:
                try:
                    results = self.run_comprehensive_ocr(variant['image'], variant['name'])
                    all_results.extend(results)
                    logger.debug(f"Extracted {len(results)} results from {variant['name']}")
                except Exception as e:
                    logger.warning(f"OCR failed for variant {variant['name']}: {str(e)}")

            logger.info(f"Total raw OCR results: {len(all_results)}")

            # Filter by confidence and validity
            filtered_results = [
                r for r in all_results 
                if r['confidence'] >= self.min_confidence and self.is_valid_text_advanced(r['text'])
            ]
            logger.info(f"After filtering: {len(filtered_results)} results")

            # Sort by confidence for better merging decisions
            filtered_results.sort(key=lambda x: x['confidence'], reverse=True)

            # Merge similar/overlapping detections
            merged_results = self._merge_similar_detections(filtered_results)
            logger.info(f"After merging: {len(merged_results)} results")

            # Consolidate overlapping results
            consolidated = self.consolidate_overlapping_results(merged_results)
            logger.info(f"After consolidation: {len(consolidated)} results")

            # Apply LLM corrections if available
            if self.llm_enabled:
                consolidated = self.apply_llm_corrections(consolidated)
                logger.info("Applied LLM corrections")

            # Final cleanup and deduplication
            final_results = self._final_cleanup(consolidated)

            # Sort by reading order (top to bottom, left to right)
            final_results.sort(key=lambda x: (x['bbox'][1], x['bbox'][0]))

            logger.info(f"Final results: {len(final_results)} text elements")
            return final_results

        except Exception as e:
            logger.error(f"Text extraction failed: {str(e)}")
            return []

    def _merge_similar_detections(self, results: List[Dict]) -> List[Dict]:
        """Merge similar detections using advanced clustering"""
        if not results:
            return []

        merged = []
        used_indices = set()

        for i, result in enumerate(results):
            if i in used_indices:
                continue

            # Find all results that should be merged with current one
            merge_group = [result]
            for j in range(i + 1, len(results)):
                if j in used_indices:
                    continue

                if self.should_merge_advanced(result, results[j]):
                    merge_group.append(results[j])
                    used_indices.add(j)

            # Merge the group
            if len(merge_group) == 1:
                merged.append(merge_group[0])
            else:
                merged.append(self.merge_detections_advanced(merge_group))

            used_indices.add(i)

        return merged

    def _final_cleanup(self, results: List[Dict]) -> List[Dict]:
        """Final cleanup with deduplication and quality filtering"""
        final_results = []
        seen_texts = set()

        for item in results:
            # Clean and normalize text
            clean_text = self.clean_text_advanced(item['text'])

            # Skip if text is invalid or duplicate
            if not self.is_valid_text_advanced(clean_text):
                continue

            text_key = clean_text.lower().strip()
            if text_key in seen_texts:
                continue

            # Update item with cleaned text
            item['text'] = clean_text
            final_results.append(item)
            seen_texts.add(text_key)

        return final_results

    def save_results(self, results: List[Dict], output_path: str):
        """Save extraction results to JSON file"""
        # Prepare results for JSON serialization
        serializable_results = []
        for result in results:
            serializable_result = {
                'text': result['text'],
                'bbox': result['bbox'],
                'confidence': float(result['confidence']),
                'variants': result.get('variants', [result.get('variant', 'unknown')]),
                'configs': result.get('configs', [result.get('config', 'unknown')]),
                'merged_count': result.get('merged_count', 1),
                'is_merged': result.get('is_merged', False),
                'llm_corrected': result.get('llm_corrected', False)
            }
            serializable_results.append(serializable_result)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'total_results': len(serializable_results),
                'extraction_metadata': {
                    'min_confidence': self.min_confidence,
                    'llm_enabled': self.llm_enabled,
                    'variants_used': len(self.preprocess_image(np.zeros((100, 100)))),
                    'configs_used': len(self.ocr_configs)
                },
                'results': serializable_results
            }, f, indent=2, ensure_ascii=False)

    def get_summary(self, results: List[Dict]) -> Dict:
        """Get summary statistics of extraction results"""
        if not results:
            return {'total': 0}

        confidences = [r['confidence'] for r in results]
        text_lengths = [len(r['text']) for r in results]

        return {
            'total_elements': len(results),
            'avg_confidence': mean(confidences),
            'min_confidence': min(confidences),
            'max_confidence': max(confidences),
            'avg_text_length': mean(text_lengths),
            'merged_elements': sum(1 for r in results if r.get('is_merged', False)),
            'llm_corrected': sum(1 for r in results if r.get('llm_corrected', False)),
            'unique_variants': len(set(v for r in results for v in r.get('variants', []))),
            'text_preview': [r['text'][:30] + ('...' if len(r['text']) > 30 else '') for r in results[:5]]
        }


# Example usage and testing
def main():
    """Example usage of the unified text extractor"""
    # Initialize extractor
    extractor = UnifiedTextExtractor()

    # Test with an image
    image_path = "TTI-Page-2.drawio.png"  # Replace with your image path

    try:
        # Extract text
        results = extractor.extract_text(image_path)

        # Print results
        print(f"\n{'='*60}")
        print(f"UNIFIED TEXT EXTRACTION RESULTS")
        print(f"{'='*60}")

        summary = extractor.get_summary(results)
        print(f"Summary: {summary}")

        print(f"\nExtracted {len(results)} text elements:")
        print(f"{'Index':<5} {'Text':<30} {'Confidence':<10} {'Merged':<7} {'LLM':<5}")
        print(f"{'-'*60}")

        for i, result in enumerate(results, 1):
            text_preview = result['text'][:27] + '...' if len(result['text']) > 30 else result['text']
            is_merged = 'Yes' if result.get('is_merged', False) else 'No'
            llm_corrected = 'Yes' if result.get('llm_corrected', False) else 'No'

            print(f"{i:<5} {text_preview:<30} {result['confidence']:<10.1f} {is_merged:<7} {llm_corrected:<5}")

        # Save results
        output_path = "extracted_text_unified.json"
        extractor.save_results(results, output_path)
        print(f"\nResults saved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")
        print("Please provide a valid image path")


if __name__ == "__main__":
    main()