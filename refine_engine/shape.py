import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
import json
import os
import logging
from dataclasses import dataclass, asdict
from enum import Enum, auto
from pathlib import Path
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ShapeType(Enum):
    TRIANGLE = auto()
    RECTANGLE = auto()
    SQUARE = auto()
    PENTAGON = auto()
    DIAMOND = auto()
    HEXAGON = auto()
    CIRCLE = auto()
    POLYGON = auto()
    UNKNOWN = auto()


@dataclass
class ShapeMetadata:
    id: int
    type: ShapeType
    area: float
    perimeter: float
    vertices: int
    bounding_box: Tuple[int, int, int, int]
    aspect_ratio: float
    extent: float
    solidity: float
    center: Tuple[int, int]
    radius: float
    contour: np.ndarray
    image_path: Optional[str] = None
    mask_path: Optional[str] = None


class FlowchartShapeExtractor:
    def __init__(
            self,
            min_area: int = 300,
            gaussian_kernel_size: Tuple[int, int] = (3, 3),
            adaptive_thresh_block_size: int = 9,
            adaptive_thresh_constant: int = 2,
            epsilon_factor: float = 0.03,  # Increased for better approximation
            circularity_threshold: float = 0.75,  # Slightly increased
            aspect_ratio_tolerance: float = 0.15  # Increased tolerance
    ):
        """
        Initialize the shape extractor with configurable parameters.

        Args:
            min_area: Minimum contour area to consider as a valid shape
            gaussian_kernel_size: Kernel size for Gaussian blur
            adaptive_thresh_block_size: Block size for adaptive thresholding
            adaptive_thresh_constant: Constant subtracted from mean for thresholding
            epsilon_factor: Factor for contour approximation (percentage of perimeter)
            circularity_threshold: Threshold for classifying as circle
            aspect_ratio_tolerance: Tolerance for square detection (1.0 ± tolerance)
        """
        self.min_area = min_area
        self.gaussian_kernel_size = gaussian_kernel_size
        self.adaptive_thresh_block_size = adaptive_thresh_block_size
        self.adaptive_thresh_constant = adaptive_thresh_constant
        self.epsilon_factor = epsilon_factor
        self.circularity_threshold = circularity_threshold
        self.aspect_ratio_tolerance = aspect_ratio_tolerance

        self.original_image: Optional[np.ndarray] = None
        self.processed_image: Optional[np.ndarray] = None
        self.shapes: List[ShapeMetadata] = []

    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """Load and validate the input image."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        if not isinstance(image_path, (str, Path)):
            raise TypeError("image_path must be a string or Path object")

        try:
            self.original_image = cv2.imread(str(image_path))
            if self.original_image is None:
                raise ValueError(f"Failed to load image from {image_path} - may be corrupt or unsupported format")
            return self.original_image
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            raise

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for shape detection."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Adaptive histogram equalization
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            # Modified blurring
            blurred = cv2.bilateralFilter(gray, 5, 75, 75)  # Preserves edges better

            # Apply Gaussian blur
            """
            blurred = cv2.GaussianBlur(
                gray,
                self.gaussian_kernel_size,
                0
            )

            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                self.adaptive_thresh_block_size,
                self.adaptive_thresh_constant
            )
            """
            thresh = cv2.adaptiveThreshold(
                blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                self.adaptive_thresh_block_size,
                3  # Increased constant
            )

            # Morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            # kernel = np.ones((3, 3), np.uint8)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

            self.processed_image = thresh
            return thresh
        except Exception as e:
            logger.error(f"Error during image preprocessing: {e}")
            raise

    def detect_contours(self, processed_image: np.ndarray) -> List[np.ndarray]:
        """Detect and filter contours in the processed image."""
        try:
            contours, _ = cv2.findContours(
                processed_image,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # Filter contours by area
            filtered_contours = [
                c for c in contours
                if cv2.contourArea(c) > self.min_area
            ]

            if not filtered_contours:
                logger.warning("No contours found meeting area threshold")

            return filtered_contours
        except Exception as e:
            logger.error(f"Error during contour detection: {e}")
            raise

    def _calculate_shape_properties(self, contour: np.ndarray) -> Dict[str, Any]:
        """Calculate geometric properties of a contour with additional metrics."""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        # Try different epsilon values for better approximation
        epsilon = self.epsilon_factor * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        vertices = len(approx)

        # If we get too many vertices, try a more aggressive approximation
        if vertices > 8:
            epsilon = 0.05 * perimeter  # More aggressive
            approx = cv2.approxPolyDP(contour, epsilon, True)
            vertices = len(approx)

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 1.0
        extent = float(area) / (w * h) if (w * h) > 0 else 0.0

        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0.0

        # Improved circularity calculation with safety check
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0

        # Calculate rectangularity (how well shape fits its bounding rectangle)
        bbox_area = w * h
        rectangularity = area / bbox_area if bbox_area > 0 else 0.0

        return {
            'contour': contour,
            'area': area,
            'perimeter': perimeter,
            'vertices': vertices,
            'bounding_box': (x, y, w, h),
            'aspect_ratio': aspect_ratio,
            'extent': extent,
            'solidity': solidity,
            'center': (int(cx), int(cy)),
            'radius': radius,
            'circularity': circularity,
            'rectangularity': rectangularity,
            'approx': approx
        }

    def classify_shape(self, contour: np.ndarray) -> ShapeMetadata:
        """Final tuned classification logic."""
        try:
            props = self._calculate_shape_properties(contour)

            vertices = props['vertices']
            circularity = props['circularity']
            aspect_ratio = props['aspect_ratio']
            rectangularity = props['rectangularity']
            solidity = props['solidity']
            extent = props['extent']
            area = props['area']

            shape_type = ShapeType.UNKNOWN

            if (vertices == 4 and
                0.8 <= aspect_ratio <= 1.2 and
                solidity > 0.85 and
                rectangularity < 0.7):
                shape_type = ShapeType.DIAMOND

            # PRIORITY 1: Circle detection (for ovals and rounded shapes)
            if circularity > 0.6 or (vertices > 8 and circularity > 0.3):
                shape_type = ShapeType.CIRCLE

            # PRIORITY 2: Triangle detection (strict)
            elif vertices == 3 and solidity > 0.7:
                shape_type = ShapeType.TRIANGLE

            # PRIORITY 3: Rectangle/Square detection (most important for flowcharts)
            elif vertices == 4:
                # Check aspect ratio for square vs rectangle
                if abs(aspect_ratio - 1.0) <= self.aspect_ratio_tolerance:
                    shape_type = ShapeType.SQUARE
                else:
                    shape_type = ShapeType.RECTANGLE

            # PRIORITY 4: Pentagon and Hexagon (strict criteria)
            elif vertices == 5 and solidity > 0.8:
                shape_type = ShapeType.PENTAGON
            elif vertices == 6 and solidity > 0.8:
                shape_type = ShapeType.HEXAGON

            # PRIORITY 5: Multi-vertex shapes (often noisy rectangles in flowcharts)
            elif 4 < vertices <= 8:
                # Most multi-vertex shapes in flowcharts are actually rectangles
                if rectangularity > 0.4 and solidity > 0.6:
                    if abs(aspect_ratio - 1.0) <= self.aspect_ratio_tolerance:
                        shape_type = ShapeType.SQUARE
                    else:
                        shape_type = ShapeType.RECTANGLE
                else:
                    shape_type = ShapeType.POLYGON

            # PRIORITY 6: High vertex count (likely circles or complex polygons)
            elif vertices > 8:
                if circularity > 0.3:
                    shape_type = ShapeType.CIRCLE
                else:
                    shape_type = ShapeType.POLYGON

            # PRIORITY 7: Fallback
            else:
                if area > 1000 and solidity > 0.5:  # Only classify large, solid shapes
                    shape_type = ShapeType.POLYGON
                else:
                    shape_type = ShapeType.UNKNOWN

            return ShapeMetadata(
                id=-1,
                type=shape_type,
                area=props['area'],
                perimeter=props['perimeter'],
                vertices=props['vertices'],
                bounding_box=props['bounding_box'],
                aspect_ratio=props['aspect_ratio'],
                extent=props['extent'],
                solidity=props['solidity'],
                center=props['center'],
                radius=props['radius'],
                contour=contour
            )
        except Exception as e:
            logger.error(f"Error classifying shape: {e}")
            raise

    def extract_shape_region(
            self,
            shape_info: ShapeMetadata,
            padding: int = 10
    ) -> np.ndarray:
        """Extract the region containing the shape with padding."""
        try:
            x, y, w, h = shape_info.bounding_box

            # Calculate padded coordinates with boundary checks
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(self.original_image.shape[1], x + w + padding)
            y_end = min(self.original_image.shape[0], y + h + padding)

            return self.original_image[y_start:y_end, x_start:x_end]
        except Exception as e:
            logger.error(f"Error extracting shape region: {e}")
            raise

    def create_shape_mask(
            self,
            contour: np.ndarray,
            image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """Create a binary mask for the shape."""
        try:
            mask = np.zeros(image_shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [contour], 255)
            return mask
        except Exception as e:
            logger.error(f"Error creating shape mask: {e}")
            raise

    def extract_shapes(
            self,
            image_path: Union[str, Path],
            visualize: bool = False,
            max_shapes_to_visualize: int = 12,
            save_intermediate: bool = False,
            output_dir: Optional[Union[str, Path]] = None
    ) -> List[ShapeMetadata]:
        """
        Main method to extract all shapes from the image.

        Args:
            image_path: Path to the input image
            visualize: Whether to display visualization of results
            max_shapes_to_visualize: Maximum number of shapes to show in visualization
            save_intermediate: Whether to save intermediate processing images
            output_dir: Directory to save intermediate results (if save_intermediate is True)

        Returns:
            List of ShapeMetadata objects containing extracted shape information

        Raises:
            ValueError: If image cannot be loaded or processed
            RuntimeError: For other processing errors
        """
        try:
            # Validate input path
            if not Path(image_path).exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")

            # Load and preprocess image
            original = self.load_image(image_path)
            processed = self.preprocess_image(original)

            # Optionally save intermediate processed image
            if save_intermediate and output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_dir / "processed_image.png"), processed)

            # Detect contours
            contours = self.detect_contours(processed)

            if not contours:
                logger.warning("No shapes detected in the image")
                return []

            # Classify and extract each shape
            self.shapes = []
            for i, contour in enumerate(contours):
                try:
                    shape_info = self.classify_shape(contour)
                    shape_info.id = i

                    # Extract shape region
                    shape_region = self.extract_shape_region(shape_info)

                    # Create shape mask
                    mask = self.create_shape_mask(contour, original.shape)

                    # Optionally save individual shape images
                    if save_intermediate and output_dir:
                        cv2.imwrite(str(output_dir / f"shape_{i}_region.png"), shape_region)
                        cv2.imwrite(str(output_dir / f"shape_{i}_mask.png"), mask)

                    # Store paths if saving was requested
                    shape_info.image_path = str(output_dir / f"shape_{i}_region.png") if save_intermediate else None
                    shape_info.mask_path = str(output_dir / f"shape_{i}_mask.png") if save_intermediate else None

                    self.shapes.append(shape_info)

                except Exception as e:
                    logger.warning(f"Skipping contour {i} due to error: {e}")
                    continue

            if visualize:
                try:
                    self.visualize_results(max_shapes=max_shapes_to_visualize)
                except Exception as e:
                    logger.error(f"Visualization failed: {e}")

            return self.shapes

        except FileNotFoundError as e:
            logger.error(f"File error: {e}")
            raise
        except cv2.error as e:
            logger.error(f"OpenCV processing error: {e}")
            raise RuntimeError("Image processing failed") from e
        except Exception as e:
            logger.error(f"Unexpected error during shape extraction: {e}")
            raise RuntimeError("Shape extraction failed") from e

    def save_extracted_shapes(
            self,
            output_dir: Union[str, Path],
            save_images: bool = True,
            save_masks: bool = True,
            save_metadata: bool = True
    ) -> List[ShapeMetadata]:
        """Save extracted shapes to disk."""
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            if not self.shapes:
                logger.warning("No shapes to save - run extract_shapes() first")
                return []

            saved_shapes = []
            for shape in self.shapes:
                try:
                    shape_data = asdict(shape)

                    if save_images:
                        shape_region = self.extract_shape_region(shape)
                        img_path = output_dir / f"shape_{shape.id}_{shape.type.name.lower()}.png"
                        cv2.imwrite(str(img_path), shape_region)
                        shape_data['image_path'] = str(img_path)

                    if save_masks:
                        mask = self.create_shape_mask(
                            shape.contour,
                            self.original_image.shape
                        )
                        mask_path = output_dir / f"mask_{shape.id}_{shape.type.name.lower()}.png"
                        cv2.imwrite(str(mask_path), mask)
                        shape_data['mask_path'] = str(mask_path)

                    saved_shapes.append(shape_data)
                except Exception as e:
                    logger.warning(f"Failed to save shape {shape.id}: {e}")
                    continue

            if save_metadata:
                metadata_path = output_dir / 'shapes_metadata.json'
                with open(metadata_path, 'w') as f:
                    json.dump(saved_shapes, f, indent=2, default=str)

            return saved_shapes
        except Exception as e:
            logger.error(f"Error saving extracted shapes: {e}")
            raise

    def visualize_results(self, max_shapes: int = 6):
        """Visualize the extracted shapes with a flexible layout."""
        try:
            if not self.shapes:
                logger.warning("No shapes to visualize")
                return

            # Calculate how many shapes we'll actually show
            num_shapes_to_show = min(len(self.shapes), max_shapes)

            # Create a figure with appropriate size (dynamic based on number of shapes)
            base_height = 10
            additional_height = 3 * ((num_shapes_to_show + 2) // 3)
            plt.figure(figsize=(15, base_height + additional_height))

            # Grid layout configuration
            grid_rows = 2 + ((num_shapes_to_show + 2) // 3)  # 2 fixed rows + dynamic
            grid_cols = 3

            # Original image
            plt.subplot(grid_rows, grid_cols, 1)
            plt.imshow(cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB))
            plt.title('Original Image')
            plt.axis('off')

            # Processed image
            plt.subplot(grid_rows, grid_cols, 2)
            plt.imshow(self.processed_image, cmap='gray')
            plt.title('Processed Image')
            plt.axis('off')

            # Results with all shapes
            vis_image = self.original_image.copy()
            for shape in self.shapes:
                cv2.drawContours(vis_image, [shape.contour], -1, (0, 255, 0), 2)
                x, y, w, h = shape.bounding_box
                cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(
                    vis_image, f"{shape.type.name} {shape.id}",
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                )

            plt.subplot(grid_rows, grid_cols, 3)
            plt.imshow(cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB))
            plt.title('Detected Shapes')
            plt.axis('off')

            # Show individual shapes in a flexible grid
            for i, shape in enumerate(self.shapes[:num_shapes_to_show]):
                plt.subplot(grid_rows, grid_cols, 4 + i)
                shape_region = self.extract_shape_region(shape)
                plt.imshow(cv2.cvtColor(shape_region, cv2.COLOR_BGR2RGB))
                plt.title(f"{shape.type.name.title()} {shape.id}")
                plt.axis('off')

            plt.tight_layout()
            plt.show()
        except Exception as e:
            logger.error(f"Error during visualization: {e}")
            raise

    def get_shape_by_type(self, shape_type: ShapeType) -> List[ShapeMetadata]:
        """Get all shapes of a specific type."""
        return [shape for shape in self.shapes if shape.type == shape_type]

    def get_shape_by_id(self, shape_id: int) -> Optional[ShapeMetadata]:
        """Get a specific shape by ID."""
        try:
            return next(shape for shape in self.shapes if shape.id == shape_id)
        except StopIteration:
            logger.warning(f"No shape found with ID {shape_id}")
            return None

    def get_shapes_summary(self) -> Dict[str, int]:
        """Get summary of detected shapes."""
        summary = {}
        for shape in self.shapes:
            shape_name = shape.type.name
            summary[shape_name] = summary.get(shape_name, 0) + 1
        return summary

    def detect_contours(self, processed_image: np.ndarray) -> List[np.ndarray]:
        """Improved contour detection with better filtering."""
        try:
            contours, _ = cv2.findContours(
                processed_image,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # More aggressive filtering to focus on main shapes
            filtered_contours = []
            for contour in contours:
                area = cv2.contourArea(contour)

                # Higher area threshold to focus on main shapes
                if area < self.min_area:
                    continue

                # Bounding box filtering
                x, y, w, h = cv2.boundingRect(contour)
                if w < 15 or h < 15:  # Minimum size filter
                    continue

                # Aspect ratio filtering (remove very thin shapes)
                aspect_ratio = float(w) / h if h > 0 else 0
                if aspect_ratio > 20 or aspect_ratio < 0.05:  # Very thin shapes
                    continue

                # Solidity filtering (remove irregular shapes)
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = area / hull_area
                    if solidity < 0.3:  # Remove very irregular shapes
                        continue

                # Perimeter filtering
                perimeter = cv2.arcLength(contour, True)
                if perimeter < 50:  # Too small perimeter
                    continue

                filtered_contours.append(contour)

            # Sort by area and take only the most significant shapes
            filtered_contours.sort(key=cv2.contourArea, reverse=True)

            # Limit to top 15 shapes to focus on main elements
            if len(filtered_contours) > 15:
                filtered_contours = filtered_contours[:15]

            logger.info(f"Found {len(filtered_contours)} valid contours out of {len(contours)} total")
            return filtered_contours

        except Exception as e:
            logger.error(f"Error during contour detection: {e}")
            raise


if __name__ == "__main__":
    try:
        extractor = FlowchartShapeExtractor(
            min_area=200,  # Even lower threshold
            gaussian_kernel_size=(3, 3),
            adaptive_thresh_block_size=7,
            circularity_threshold=0.5,  # More lenient for imperfect circles
            aspect_ratio_tolerance=0.25,  # More tolerant
            epsilon_factor=0.03  # Better for complex shapes
        )

        shapes = extractor.extract_shapes(
            "multienhance.png",
            visualize=True,
            max_shapes_to_visualize=20  # Increased
        )

        if shapes:
            print(f"Found {len(shapes)} shapes:")
            summary = extractor.get_shapes_summary()
            for shape_type, count in summary.items():
                print(f"  {shape_type}: {count}")

            # Show detailed breakdown
            print("\nShape Details:")
            for i, shape in enumerate(shapes):
                print(f"  Shape {i}: {shape.type.name} (Area: {shape.area:.0f}, Vertices: {shape.vertices})")

            extractor.save_extracted_shapes("output_shapes")

    except Exception as e:
        logger.error(f"Application error: {e}")
