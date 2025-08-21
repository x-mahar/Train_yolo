import cv2
import numpy as np
import matplotlib.pyplot as plt


def simple_preprocess_flowchart(image_path, debug=True):
    """
    Simple, effective preprocessing for flowchart images
    Focus: Keep it simple and preserve shapes
    """

    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    original = img.copy()
    results = {'original': original}

    # STEP 1: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    results['grayscale'] = gray

    # STEP 2: Simple noise reduction
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    results['blurred'] = blurred

    # STEP 3: Simple binary thresholding - JUST OTSU
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results['binary'] = binary

    # STEP 4: Invert if needed (shapes should be white on black for contour detection)
    # Count white vs black pixels to determine if inversion needed
    white_pixels = np.sum(binary == 255)
    black_pixels = np.sum(binary == 0)

    if white_pixels > black_pixels:
        # More white than black - likely background is white, so invert
        binary = cv2.bitwise_not(binary)
        print("Inverted image (shapes now white on black)")

    results['final'] = binary

    # Show results
    if debug:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Original
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original')
        axes[0].axis('off')

        # Grayscale
        axes[1].imshow(gray, cmap='gray')
        axes[1].set_title('Grayscale')
        axes[1].axis('off')

        # Blurred
        axes[2].imshow(blurred, cmap='gray')
        axes[2].set_title('Slightly Blurred')
        axes[2].axis('off')

        # Final
        axes[3].imshow(binary, cmap='gray')
        axes[3].set_title('Final Binary (Ready for Shape Detection)')
        axes[3].axis('off')

        plt.tight_layout()
        plt.show()

    # Test contour detection with better parameters
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Found {len(contours)} total contours")

    # Better filtering for actual flowchart shapes
    valid_contours = []
    min_area = 1500  # Increase minimum area to filter out small symbols/text
    max_area = binary.shape[0] * binary.shape[1] * 0.3  # Don't take shapes larger than 30% of image

    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Additional shape validation
            # Check if contour is roughly rectangular/geometric (not random text/symbols)
            peri = cv2.arcLength(contour, True)
            if peri > 0:
                approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

                # Filter based on number of vertices (geometric shapes have fewer vertices)
                if len(approx) >= 3 and len(approx) <= 12:  # 3-12 vertices for geometric shapes
                    # Check aspect ratio to filter out very thin lines
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = max(w, h) / min(w, h)
                    if aspect_ratio < 10:  # Not too thin/long
                        valid_contours.append(contour)

    print(f"Found {len(valid_contours)} meaningful shapes after filtering")
    print(f"- Min area: {min_area}")
    print(f"- Max area: {max_area}")
    print("- Filtered by: area, vertex count (3-12), aspect ratio (<10)")

    return binary, results, valid_contours


def visualize_detected_shapes(image, contours):
    """Show what shapes were detected with better visualization"""
    # Create colored image to show detected contours
    result_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Draw contours with different colors based on shape characteristics
    colors = [(0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0), (255, 0, 255)]

    print("\n--- Shape Analysis ---")
    for i, contour in enumerate(contours):
        color = colors[i % len(colors)]
        cv2.drawContours(result_img, [contour], -1, color, 3)

        # Analyze shape characteristics
        area = cv2.contourArea(contour)
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(contour)

        # Determine likely shape type
        vertices = len(approx)
        aspect_ratio = max(w, h) / min(w, h)

        if vertices == 4 and 0.8 <= aspect_ratio <= 1.2:
            shape_type = "Square"
        elif vertices == 4:
            shape_type = "Rectangle"
        elif vertices == 3:
            shape_type = "Triangle"
        elif 5 <= vertices <= 8:
            shape_type = "Polygon"
        else:
            shape_type = "Complex"

        print(f"Shape {i}: {shape_type}, Area: {area:.0f}, Vertices: {vertices}, AspectRatio: {aspect_ratio:.2f}")

        # Add shape info to image
        cx, cy = x + w // 2, y + h // 2
        cv2.putText(result_img, f"{i}:{shape_type[:4]}", (cx - 20, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    plt.figure(figsize=(15, 10))
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.title(f'Detected Flowchart Shapes ({len(contours)} found)')
    plt.axis('off')
    plt.show()

    return result_img


# Usage
if __name__ == "__main__":
    # UPDATE THIS PATH
    image_path = "hdDandA.png"

    try:
        processed_img, intermediate_results, shapes = simple_preprocess_flowchart(image_path, debug=True)

        print("✅ Simple preprocessing completed!")
        print(f"Final image ready for shape detection")

        # Show detected shapes
        if len(shapes) > 0:
            visualize_detected_shapes(processed_img, shapes)
        else:
            print("⚠️ No shapes detected - try adjusting min_area parameter")

        # Save result
        # cv2.imwrite("simple_preprocessed.jpg", processed_img)

    except Exception as e:
        print(f"❌ Error: {e}")