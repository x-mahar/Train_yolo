import cv2
import pytesseract
import numpy as np
from typing import List, Dict, Optional
import re
from statistics import median, mean
from itertools import combinations
from difflib import SequenceMatcher
import logging
import json
import time
import logging


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobustTextExtractor:
    def __init__(self):
        # Configuration parameters
        self.min_confidence = 75  # Minimum confidence threshold
        self.max_text_length = 50  # Maximum characters in a single detection
        self.min_text_length = 3  # Minimum characters to consider
        self.max_text_words = 5  # Maximum words in a single detection
        self.overlap_threshold = 0.5  # IoU threshold for merging
        self.similarity_threshold = 0.7  # Text similarity threshold for merging
        self.llm_enabled = False
        self._init_llm()

        # Initialize OCR engines
        self._init_ocr_engines()

    def _init_llm(self):
        """Initialize LLM connection if available"""
        try:
            import ollama
            self.ollama = ollama
            self.llm_enabled = True
            logger.info("Ollama LLM initialized")
        except ImportError:
            logger.warning("Ollama not available - LLM corrections disabled")
            self.llm_enabled = False

    def correct_with_llm(self, text: str, context: str = "") -> str:
        """Use LLM to correct OCR text with optional context"""
        if not self.llm_enabled:
            return text

        try:
            prompt = f"""Correct this OCR text exactly, maintaining capitalization and punctuation:

            Original: {text}
            {f"Context: {context}" if context else ""}
            Corrected: """

            response = self.ollama.generate(
                model="mistral",  # or any other suitable model
                prompt=prompt,
                options={"temperature": 0.1}  # Low temperature for minimal creativity
            )
            return response['response'].strip()
        except Exception as e:
            logger.warning(f"LLM correction failed: {e}")
            return text

    def enhance_with_llm(self, items: List[Dict]) -> List[Dict]:
        """Atomic LLM correction with strict text replacement"""
        if not self.llm_enabled or not items:
            return items

            # Step 1: Pre-filter problematic items
        correction_needed = []
        for idx, item in enumerate(items):
            text = item['text'].strip()

            # Skip items that are already clean
            if (len(text) >= 3 and
                    text.isalpha() and
                    text[0].isupper() and
                    item['confidence'] > 85):
                continue

            # Skip verbatim error messages
            if any(phrase in text for phrase in ['correct version', 'should be']):
                continue

            correction_needed.append((idx, item))

        # Step 2: Process each item individually
        for idx, item in correction_needed:
            original = item['text']
            try:
                # Constrained prompt for minimal response
                response = self.ollama.generate(
                    model="mistral",
                    prompt=f"Return ONLY the corrected word for '{original}':",
                    options={
                        "temperature": 0,
                        "max_length": 12,  # Force single-word responses
                        "stop": ["\n", ".", ","]
                    }
                )
                corrected = response['response'].strip(' "\'')

                # Strict validation
                if (corrected and
                        corrected != original and
                        corrected.isalpha() and
                        2 <= len(corrected) <= 20):
                    items[idx]['text'] = corrected
                    items[idx]['llm_corrected'] = True

            except Exception as e:
                logger.warning(f"Correction failed for '{original}': {e}")
                continue

        # Step 3: Post-filter any remaining artifacts
        return [item for item in items if not any(
            phrase in item['text'] for phrase in [
                'correct version',
                'should be',
                'corrected text'
            ]
        )]
    def _needs_llm_correction(self, text: str) -> bool:
        """Smart detection of texts needing correction"""
        text = text.strip()

        # Don't correct already good text
        if len(text) >= 6 and text.isalpha() and text[0].isupper():
            return False

        # Likely needs correction if:
        # - Very short but not common words
        # - Contains mixed letter/number patterns
        # - Has unusual character combinations
        return (
                (len(text) < 3 and text.lower() not in {'a', 'i', 'to'}) or
                re.search(r'[0-9]', text) or  # Numbers in non-numeric text
                re.search(r'[^a-zA-Z0-9\-.,]', text) or  # Strange characters
                any(c.isupper() for c in text[1:])  # Mid-word capitals
        )

    def _create_smart_batches(self, items: List[Dict]) -> List[List[Dict]]:
        """
        Create intelligent batches based on:
        - Spatial proximity
        - Text length
        - Confidence levels
        """
        batches = []
        current_batch = []

        for item in sorted(items, key=lambda x: x['bbox'][1]):  # Sort by Y position
            # Start new batch if:
            # - Batch too large
            # - Vertical gap too big
            # - Different text type
            if (current_batch and
                    (len(current_batch) >= 5 or
                     abs(item['bbox'][1] - current_batch[-1]['bbox'][1]) > 20 or
                     self._is_different_type(item, current_batch[-1]))):
                batches.append(current_batch)
                current_batch = []

            current_batch.append(item)

        if current_batch:
            batches.append(current_batch)

        return batches

    def _is_different_type(self, item1: Dict, item2: Dict) -> bool:
        """Check if texts are likely different categories"""
        # Different lengths
        if abs(len(item1['text']) - len(item2['text'])) > 8:
            return True

        # Different character sets
        char_types1 = sum(c.isalpha() for c in item1['text'])
        char_types2 = sum(c.isalpha() for c in item2['text'])
        return abs(char_types1 - char_types2) / max(len(item1['text']), 1) > 0.5

    def _build_llm_prompt(self, texts: List[str]) -> str:
        """Build language-agnostic correction prompt"""
        return f"""Correct these OCR results exactly as they appear in the document:

        Rules:
        1. Preserve original capitalization and punctuation
        2. Only fix obvious OCR errors
        3. Keep technical terms unchanged
        4. Maintain line breaks if present

        Examples:
        - "Inpu" → "Input"
        - "qhe" → "the"
        - "re-ente" → "re-enter"
        - "Process0n" → "ProcessOn"

        Texts to correct (return as JSON list in same order):
        {json.dumps(texts)}
        """

    def _init_ocr_engines(self):
        """Initialize available OCR engines"""
        # Tesseract configuration
        pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

        # Other OCR engines could be initialized here
        self.engines = ['tesseract']

    def preprocess_image(self, image: np.ndarray) -> List[Dict[str, np.ndarray]]:
        """Generate multiple preprocessing variants of the image"""
        variants = []

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Original grayscale
        variants.append({'name': 'original', 'image': gray})

        # Adaptive threshold
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        variants.append({'name': 'adaptive_thresh', 'image': adaptive})

        # Otsu's threshold
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append({'name': 'otsu_thresh', 'image': otsu})

        # Gaussian blur + threshold
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, blur_thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append({'name': 'gaussian_blur', 'image': blur_thresh})

        # Edge enhancement
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        variants.append({'name': 'edge_enhanced', 'image': sharpened})

        # Scale variants
        for scale in [0.8, 1.5, 2.0]:
            scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            variants.append({'name': f'scaled_{scale}x', 'image': scaled})

        return variants

    def run_tesseract(self, image: np.ndarray, config: str = '') -> List[Dict]:
        """Run Tesseract OCR with various configurations"""
        results = []

        # Try multiple page segmentation modes
        for psm in [3, 6, 11]:
            try:
                custom_config = f'--oem 3 --psm {psm} {config}'
                data = pytesseract.image_to_data(
                    image, config=custom_config, output_type=pytesseract.Output.DICT
                )

                for i in range(len(data['text'])):
                    text = data['text'][i].strip()
                    if text and int(data['conf'][i]) > 0:
                        results.append({
                            'text': text,
                            'bbox': [
                                data['left'][i],
                                data['top'][i],
                                data['left'][i] + data['width'][i],
                                data['top'][i] + data['height'][i]
                            ],
                            'confidence': float(data['conf'][i]),
                            'engine': f'tesseract_psm{psm}'
                        })
            except Exception as e:
                logger.warning(f"Tesseract PSM {psm} failed: {str(e)}")

        return results

    def is_valid_text(self, text: str) -> bool:
        """Validate if text meets quality criteria"""
        text = text.strip()

        # Length checks
        if not (self.min_text_length <= len(text) <= self.max_text_length):
            return False

        # Word count check
        words = text.split()
        if len(words) > self.max_text_words:
            return False

        # Common false positive patterns
        if re.match(r'^[^a-zA-Z0-9]+$', text):  # No alphanumeric characters
            return False

        if re.match(r'^[0-9\W]+$', text):  # Numbers/symbols only
            return False

        return True

    def calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate Intersection over Union for two bounding boxes"""
        # Determine coordinates of intersection rectangle
        x_left = max(box1[0], box2[0])
        y_top = max(box1[1], box2[1])
        x_right = min(box1[2], box2[2])
        y_bottom = min(box1[3], box2[3])

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        # Calculate area of intersection
        intersection_area = (x_right - x_left) * (y_bottom - y_top)

        # Calculate area of both boxes
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        # Calculate IoU
        iou = intersection_area / float(box1_area + box2_area - intersection_area)
        return iou

    def text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings"""
        text1 = text1.lower().strip()
        text2 = text2.lower().strip()

        # Simple ratio comparison
        matcher = SequenceMatcher(None, text1, text2)
        return matcher.ratio()

    def should_merge(self, item1: Dict, item2: Dict) -> bool:
        """Determine if two detections should be merged"""
        # Check bounding box overlap
        iou = self.calculate_iou(item1['bbox'], item2['bbox'])
        if iou > self.overlap_threshold:
            return True

        # Check text similarity for nearby boxes
        text_sim = self.text_similarity(item1['text'], item2['text'])
        if text_sim > self.similarity_threshold:
            return True

        return False

    def merge_detections(self, items: List[Dict]) -> Dict:
        """Merge a group of similar detections"""
        # Use the text with highest confidence or longest length
        best_text = max(items, key=lambda x: (x['confidence'], len(x['text'])))['text']

        # Calculate combined bounding box
        x_min = min(item['bbox'][0] for item in items)
        y_min = min(item['bbox'][1] for item in items)
        x_max = max(item['bbox'][2] for item in items)
        y_max = max(item['bbox'][3] for item in items)

        # Calculate average confidence
        avg_conf = mean(item['confidence'] for item in items)

        return {
            'text': best_text,
            'bbox': [x_min, y_min, x_max, y_max],
            'confidence': avg_conf,
            'engines': list(set(item.get('engine', 'unknown') for item in items)),
            'merged_count': len(items)
        }

    def post_process_results(self, results: List[Dict]) -> List[Dict]:
        """Enhanced post-processing with optimized LLM integration"""
        if not results:
            return []

        # Initial filtering and merging (same as before)
        filtered = [r for r in results if r['confidence'] >= self.min_confidence and self.is_valid_text(r['text'])]
        filtered.sort(key=lambda x: x['confidence'], reverse=True)
        merged = self._merge_results(filtered)
        merged = self.enhance_with_llm(merged)

        # Optimized LLM processing
        if self.llm_enabled:
            merged = self._apply_llm_corrections(merged)

        return self._final_cleanup(merged)

    def _merge_results(self, filtered: List[Dict]) -> List[Dict]:
        """Handle the merging logic separately"""
        merged = []
        used_indices = set()

        for i, item in enumerate(filtered):
            if i in used_indices:
                continue

            group = [item]
            for j in range(i + 1, len(filtered)):
                if j in used_indices:
                    continue
                if self.should_merge(item, filtered[j]):
                    group.append(filtered[j])
                    used_indices.add(j)

            merged.append(group[0] if len(group) == 1 else self.merge_detections(group))
            used_indices.add(i)

        return merged

    def _apply_llm_corrections(self, merged: List[Dict]) -> List[Dict]:
        """Optimized LLM correction without timeout parameter"""
        if not merged or not self.llm_enabled:
            return merged

        try:
            # Prepare texts for correction in chunks
            chunk_size = 5  # Process 5 items at a time
            chunks = [merged[i:i + chunk_size] for i in range(0, len(merged), chunk_size)]

            for chunk in chunks:
                start_time = time.time()
                texts = [item['text'] for item in chunk]

                prompt = """Correct these OCR fragments exactly. Return ONLY a JSON list:\n\n""" + json.dumps(texts)

                try:
                    # Remove timeout parameter and add error handling
                    response = self.ollama.generate(
                        model="mistral",
                        prompt=prompt,
                        format="json",
                        options={
                            "temperature": 0.0,
                            "num_ctx": 2048
                        }
                    )

                    corrected_texts = json.loads(response['response'])

                    for item, corrected in zip(chunk, corrected_texts):
                        if corrected and corrected != item['text']:
                            item['text'] = corrected.strip()
                            item['llm_corrected'] = True

                except Exception as e:
                    logger.warning(f"LLM chunk processing failed: {str(e)}")
                    continue

                # Rate limiting without strict timeout
                elapsed = time.time() - start_time
                remaining_time = max(0, 1.0 - elapsed)
                time.sleep(remaining_time)

        except Exception as e:
            logger.error(f"LLM correction failed completely: {str(e)}")

        return merged

    def _final_cleanup(self, merged: List[Dict]) -> List[Dict]:
        """Handle final deduplication"""
        final_results = []
        seen_texts = set()

        for item in merged:
            clean_text = self.clean_text(item['text'])
            text_key = clean_text.lower()

            if text_key not in seen_texts:
                item['text'] = clean_text
                final_results.append(item)
                seen_texts.add(text_key)

        return final_results

    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove unwanted characters
        text = re.sub(r'[^\w\s\-.,;:!?()\'"]', '', text)

        # Fix common OCR errors
        replacements = {
            '|': 'I',
            '‘': "'",
            '`': "'",
            '“': '"',
            '”': '"',
            'ﬂ': 'fl',
            'ﬁ': 'fi'
        }

        for wrong, right in replacements.items():
            text = text.replace(wrong, right)

        # Normalize whitespace
        text = ' '.join(text.split())

        return text

    def extract_text(self, image_path: str) -> List[Dict]:
        """Main text extraction pipeline"""
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Failed to load image: {image_path}")

            # Generate preprocessing variants
            variants = self.preprocess_image(img)

            # Run OCR on all variants
            all_results = []
            for variant in variants:
                try:
                    results = self.run_tesseract(variant['image'])
                    for r in results:
                        r['variant'] = variant['name']
                    all_results.extend(results)
                except Exception as e:
                    logger.warning(f"OCR failed for {variant['name']}: {str(e)}")

            # Post-process results
            final_results = self.post_process_results(all_results)

            return final_results

        except Exception as e:
            logger.error(f"Text extraction failed: {str(e)}")
            return []


# Example usage
if __name__ == "__main__":
    extractor = RobustTextExtractor()
    results = extractor.extract_text("TTI-Page-2.drawio.png")

    print(f"Found {len(results)} text elements:")
    for i, res in enumerate(results, 1):
        print(f"{i}. '{res['text']}' (Confidence: {res['confidence']:.1f}%)")