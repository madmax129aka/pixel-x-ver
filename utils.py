"""
Pixel-X: Advanced AI-Generated Image Detection Engine
=====================================================
Multi-signal forensic analysis combining 8 detection techniques:
1. Error Level Analysis (ELA)
2. Frequency Domain Analysis (DCT/FFT)
3. Color Channel Correlation
4. Texture Consistency (LBP-based)
5. Edge Coherence Analysis
6. Noise Pattern Analysis
7. JPEG Ghost Detection
8. Saturation Distribution Analysis

References:
- Frequency-domain artifacts in synthetic images (arxiv.org/html/2510.05633v1)
- DCT-trace exploitation for deepfake detection (arxiv.org/html/2402.02209v3)
- Error Level Analysis for forgery detection (researchgate.net/publication/370601156)
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter
import os
import tempfile


def analyze_image(image_path):
    """
    Main analysis function that runs all detection methods and combines
    their scores into a final AI-detection probability.
    
    Returns:
        score (int): 0-100, higher = more likely AI-generated
        verdict (str): Human-readable verdict
        variance (float): Pixel variance
        mean_brightness (float): Mean brightness value
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        return 50, "Error: Could not read image", 0, 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.open(image_path)

    # Run all detection methods
    scores = {}
    weights = {}

    # 1. Error Level Analysis (ELA) - very effective for AI images
    scores['ela'] = _error_level_analysis(image_path, pil_img)
    weights['ela'] = 0.20

    # 2. Frequency Domain Analysis (FFT/DCT)
    scores['frequency'] = _frequency_domain_analysis(gray)
    weights['frequency'] = 0.18

    # 3. Color Channel Correlation
    scores['color_correlation'] = _color_channel_correlation(img)
    weights['color_correlation'] = 0.12

    # 4. Texture Consistency (LBP-based)
    scores['texture'] = _texture_consistency_analysis(gray)
    weights['texture'] = 0.15

    # 5. Edge Coherence
    scores['edge'] = _edge_coherence_analysis(gray)
    weights['edge'] = 0.10

    # 6. Noise Pattern Analysis
    scores['noise'] = _noise_pattern_analysis(img, gray)
    weights['noise'] = 0.12

    # 7. JPEG Ghost Detection
    scores['jpeg_ghost'] = _jpeg_ghost_detection(image_path, pil_img)
    weights['jpeg_ghost'] = 0.05

    # 8. Saturation Distribution
    scores['saturation'] = _saturation_analysis(img)
    weights['saturation'] = 0.08

    # Calculate weighted final score
    ai_probability = sum(scores[k] * weights[k] for k in scores)

    # Clamp to 0-100
    ai_probability = max(0, min(100, ai_probability))

    # Determine verdict
    if ai_probability >= 75:
        verdict = "AI-Generated ❌ (High Confidence)"
    elif ai_probability >= 55:
        verdict = "Likely AI-Generated ⚠️"
    elif ai_probability >= 40:
        verdict = "Uncertain 🔍 (Inconclusive)"
    elif ai_probability >= 25:
        verdict = "Likely Authentic ✅"
    else:
        verdict = "Authentic ✅ (High Confidence)"

    # Basic stats for display
    variance = float(np.var(img))
    mean_brightness = float(np.mean(gray))

    return int(ai_probability), verdict, variance, mean_brightness


def _error_level_analysis(image_path, pil_img):
    """
    Error Level Analysis (ELA):
    AI-generated images tend to have very uniform error levels because they
    haven't gone through real camera compression cycles. Real photos show
    varied error levels across different regions.
    
    High uniformity in ELA = likely AI-generated.
    """
    try:
        # Save at a known quality level
        temp_path = tempfile.mktemp(suffix='.jpg')
        pil_img_rgb = pil_img.convert('RGB')
        pil_img_rgb.save(temp_path, 'JPEG', quality=90)

        # Reload and compute difference
        resaved = Image.open(temp_path)
        original_arr = np.array(pil_img_rgb).astype(np.float64)
        resaved_arr = np.array(resaved).astype(np.float64)

        # ELA difference
        ela_diff = np.abs(original_arr - resaved_arr)

        # Metrics that indicate AI generation
        ela_mean = np.mean(ela_diff)
        ela_std = np.std(ela_diff)
        ela_max = np.max(ela_diff)

        # Uniformity ratio: AI images have low std relative to mean
        if ela_mean > 0:
            uniformity = 1.0 - min(ela_std / (ela_mean + 1e-8), 3.0) / 3.0
        else:
            uniformity = 0.5

        # AI images typically have very low ELA differences (uniform compression)
        # or very uniform ELA patterns
        low_ela_score = max(0, 100 - ela_mean * 8)  # Lower ELA = more AI-like
        uniformity_score = uniformity * 100

        # Combine: low ELA + high uniformity = AI
        score = 0.5 * low_ela_score + 0.5 * uniformity_score

        # Clean up
        try:
            os.remove(temp_path)
        except OSError:
            pass

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _frequency_domain_analysis(gray):
    """
    Frequency Domain Analysis (FFT):
    AI-generated images typically lack natural high-frequency noise that comes
    from camera sensors. They often show periodic patterns or unusual spectral
    energy distributions in the frequency domain.
    
    Research: arxiv.org/html/2510.05633v1 - frequency artifacts are a strong
    indicator of synthetic image generation.
    """
    try:
        # Apply FFT
        f_transform = np.fft.fft2(gray.astype(np.float64))
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.log1p(np.abs(f_shift))

        h, w = magnitude.shape
        center_y, center_x = h // 2, w // 2

        # Divide into frequency bands
        # Low frequency: center region
        radius_low = min(h, w) // 8
        radius_mid = min(h, w) // 4
        radius_high = min(h, w) // 2

        y_coords, x_coords = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)

        low_freq_mask = dist_from_center <= radius_low
        mid_freq_mask = (dist_from_center > radius_low) & (dist_from_center <= radius_mid)
        high_freq_mask = (dist_from_center > radius_mid) & (dist_from_center <= radius_high)

        low_energy = np.mean(magnitude[low_freq_mask]) if np.any(low_freq_mask) else 0
        mid_energy = np.mean(magnitude[mid_freq_mask]) if np.any(mid_freq_mask) else 0
        high_energy = np.mean(magnitude[high_freq_mask]) if np.any(high_freq_mask) else 0

        # AI images typically have:
        # - Less high-frequency energy (too smooth)
        # - Unusual ratio between frequency bands
        total_energy = low_energy + mid_energy + high_energy + 1e-8

        high_freq_ratio = high_energy / total_energy
        mid_freq_ratio = mid_energy / total_energy

        # Low high-frequency content = AI-like (cameras add sensor noise)
        # Normal photos: high_freq_ratio ~0.25-0.35
        # AI images: high_freq_ratio ~0.15-0.25
        if high_freq_ratio < 0.18:
            freq_score = 85  # Very likely AI
        elif high_freq_ratio < 0.23:
            freq_score = 65  # Somewhat AI-like
        elif high_freq_ratio < 0.28:
            freq_score = 45  # Inconclusive
        elif high_freq_ratio < 0.33:
            freq_score = 30  # Somewhat natural
        else:
            freq_score = 15  # Very natural (lots of high-freq noise)

        # Check for periodic peaks (AI artifact)
        # Look for unusual spikes in the spectrum
        magnitude_flat = magnitude.flatten()
        mean_mag = np.mean(magnitude_flat)
        std_mag = np.std(magnitude_flat)
        peak_count = np.sum(magnitude_flat > mean_mag + 3 * std_mag)
        peak_ratio = peak_count / magnitude_flat.size

        # Unusual peaks indicate AI-generated periodic artifacts
        if peak_ratio > 0.01:
            freq_score = min(100, freq_score + 15)

        return min(100, max(0, freq_score))

    except Exception:
        return 50.0


def _color_channel_correlation(img):
    """
    Color Channel Correlation:
    Real photographs have natural correlations between R, G, B channels due to
    physical lighting. AI generators often produce unnatural channel relationships
    with either too-high or too-low inter-channel correlation.
    """
    try:
        b, g, r = cv2.split(img)

        # Flatten for correlation calculation
        r_flat = r.flatten().astype(np.float64)
        g_flat = g.flatten().astype(np.float64)
        b_flat = b.flatten().astype(np.float64)

        # Calculate pairwise correlations
        rg_corr = np.corrcoef(r_flat, g_flat)[0, 1]
        rb_corr = np.corrcoef(r_flat, b_flat)[0, 1]
        gb_corr = np.corrcoef(g_flat, b_flat)[0, 1]

        # Average correlation
        avg_corr = (abs(rg_corr) + abs(rb_corr) + abs(gb_corr)) / 3

        # Correlation variance (how different are the channel pairs)
        corr_values = [abs(rg_corr), abs(rb_corr), abs(gb_corr)]
        corr_std = np.std(corr_values)

        # AI images tend to have very high uniform correlation (>0.95)
        # or unusual asymmetric correlations
        if avg_corr > 0.97:
            score = 70  # Unusually high - AI-like
        elif avg_corr > 0.93:
            score = 55
        elif avg_corr > 0.85:
            score = 35  # Normal range
        elif avg_corr > 0.70:
            score = 25  # Natural variation
        else:
            score = 40  # Unusual but could be artistic

        # Very low correlation variance = AI (too consistent)
        if corr_std < 0.02:
            score = min(100, score + 15)

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _texture_consistency_analysis(gray):
    """
    Texture Consistency using Local Binary Patterns (LBP):
    AI-generated images often have overly consistent textures or repetitive patterns.
    Real images show natural texture variety. We use a simplified LBP approach to
    measure texture distribution and detect unnatural uniformity.
    """
    try:
        h, w = gray.shape

        # Compute simplified LBP
        lbp = np.zeros_like(gray, dtype=np.uint8)
        for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, 1),
                       (1, 1), (1, 0), (1, -1), (0, -1)]:
            shifted = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
            lbp = (lbp << 1) | (shifted >= gray).astype(np.uint8)

        # Crop edges to avoid roll artifacts
        lbp = lbp[2:-2, 2:-2]

        # Compute LBP histogram
        hist, _ = np.histogram(lbp, bins=256, range=(0, 255))
        hist = hist.astype(np.float64)
        hist /= (hist.sum() + 1e-8)

        # Entropy of LBP histogram
        non_zero = hist[hist > 0]
        entropy = -np.sum(non_zero * np.log2(non_zero))

        # Split image into blocks and check texture variance
        block_size = min(h, w) // 4
        if block_size < 16:
            block_size = 16

        block_entropies = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = lbp[i:i+block_size, j:j+block_size] if i+block_size <= lbp.shape[0] and j+block_size <= lbp.shape[1] else None
                if block is not None and block.size > 0:
                    b_hist, _ = np.histogram(block, bins=256, range=(0, 255))
                    b_hist = b_hist.astype(np.float64)
                    b_hist /= (b_hist.sum() + 1e-8)
                    b_nz = b_hist[b_hist > 0]
                    b_entropy = -np.sum(b_nz * np.log2(b_nz))
                    block_entropies.append(b_entropy)

        if len(block_entropies) > 1:
            entropy_variance = np.std(block_entropies)
        else:
            entropy_variance = 0

        # AI images: lower entropy variance (too uniform texture across image)
        # Real images: higher variance (different textures in different areas)
        if entropy_variance < 0.3:
            score = 75  # Very uniform - AI-like
        elif entropy_variance < 0.6:
            score = 60
        elif entropy_variance < 1.0:
            score = 40
        elif entropy_variance < 1.5:
            score = 25
        else:
            score = 15  # High variety - natural

        # Also check overall entropy (AI tends to produce medium entropy)
        if 5.5 < entropy < 6.8:
            score = min(100, score + 10)  # Suspicious narrow range

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _edge_coherence_analysis(gray):
    """
    Edge Coherence Analysis:
    AI images tend to produce edges that are either unnaturally smooth or have
    artifacts at boundaries. Real photos have natural edge falloff patterns.
    We analyze edge gradient distributions using Canny and Sobel filters.
    """
    try:
        # Compute edges with Canny
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Sobel gradients
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

        # Gradient statistics
        grad_mean = np.mean(gradient_magnitude)
        grad_std = np.std(gradient_magnitude)
        grad_kurtosis = _kurtosis(gradient_magnitude.flatten())

        # AI images tend to have:
        # - Lower edge density (smoother overall)
        # - Lower gradient kurtosis (less sharp transitions)
        # - More uniform gradient distribution

        score = 50  # Start neutral

        # Edge density: too low = AI (overly smooth)
        if edge_density < 0.03:
            score += 20
        elif edge_density < 0.06:
            score += 10
        elif edge_density > 0.15:
            score -= 15  # Very edgy = likely real

        # Kurtosis: real images have higher kurtosis (sharper peak, heavier tails)
        if grad_kurtosis < 3:
            score += 15  # Low kurtosis = AI-like flat gradient distribution
        elif grad_kurtosis > 10:
            score -= 10  # High kurtosis = natural sharp edges

        # Coefficient of variation
        if grad_mean > 0:
            cv_ratio = grad_std / grad_mean
            if cv_ratio < 1.0:
                score += 10  # Too uniform gradients = AI
            elif cv_ratio > 2.0:
                score -= 10  # High variability = natural

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _noise_pattern_analysis(img, gray):
    """
    Noise Pattern Analysis:
    Real photos contain sensor noise (photon noise, read noise) that follows
    specific patterns. AI-generated images either lack noise entirely or have
    artificial noise that doesn't match real sensor characteristics.
    
    We extract the noise residual and analyze its statistical properties.
    """
    try:
        # Extract noise by subtracting denoised version
        denoised = cv2.GaussianBlur(gray, (5, 5), 0)
        noise_residual = gray.astype(np.float64) - denoised.astype(np.float64)

        # Noise statistics
        noise_std = np.std(noise_residual)
        noise_mean = np.mean(np.abs(noise_residual))
        noise_kurtosis = _kurtosis(noise_residual.flatten())

        # Spatial noise correlation (real noise is somewhat correlated due to sensor)
        h, w = noise_residual.shape
        if h > 10 and w > 10:
            # Check horizontal correlation
            horiz_corr = np.corrcoef(
                noise_residual[:, :-1].flatten()[:10000],
                noise_residual[:, 1:].flatten()[:10000]
            )[0, 1]
        else:
            horiz_corr = 0

        # Block-wise noise analysis
        block_size = 64
        noise_stds = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = noise_residual[i:i+block_size, j:j+block_size]
                noise_stds.append(np.std(block))

        noise_uniformity = np.std(noise_stds) / (np.mean(noise_stds) + 1e-8) if noise_stds else 0

        score = 50

        # Very low noise = likely AI (no sensor noise)
        if noise_std < 1.5:
            score += 25
        elif noise_std < 3.0:
            score += 15
        elif noise_std > 8.0:
            score -= 15  # High noise = likely real camera

        # AI noise tends to be very uniform across the image
        if noise_uniformity < 0.3:
            score += 15  # Too uniform = AI
        elif noise_uniformity > 0.8:
            score -= 10  # Varied noise = natural (different regions lit differently)

        # Real sensor noise has specific kurtosis characteristics
        if abs(noise_kurtosis) < 1:
            score += 10  # Too Gaussian = AI-generated noise
        elif noise_kurtosis > 5:
            score -= 5  # Heavy tails = sensor characteristics

        # Check correlation (real noise has slight spatial correlation)
        if abs(horiz_corr) < 0.05:
            score += 5  # Completely uncorrelated = AI-like

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _jpeg_ghost_detection(image_path, pil_img):
    """
    JPEG Ghost Detection:
    If an image was generated by AI and then saved as JPEG, it will have
    specific compression artifacts. We look for 'ghosts' by re-compressing
    at different quality levels and finding unusual patterns.
    """
    try:
        pil_rgb = pil_img.convert('RGB')
        original_arr = np.array(pil_rgb).astype(np.float64)

        min_diff = float('inf')
        best_quality = 0
        diffs = []

        # Re-compress at different quality levels
        for quality in range(50, 100, 5):
            temp_path = tempfile.mktemp(suffix='.jpg')
            pil_rgb.save(temp_path, 'JPEG', quality=quality)
            recompressed = np.array(Image.open(temp_path)).astype(np.float64)

            diff = np.mean(np.abs(original_arr - recompressed))
            diffs.append(diff)

            if diff < min_diff:
                min_diff = diff
                best_quality = quality

            try:
                os.remove(temp_path)
            except OSError:
                pass

        # Analyze the difference pattern
        diffs = np.array(diffs)
        diff_variance = np.var(diffs)
        diff_range = np.max(diffs) - np.min(diffs)

        # AI-generated images saved as PNG will show specific patterns
        # when JPEG compressed (uniform degradation)
        # Real JPEG photos will show a clear minimum at their original quality

        if min_diff < 0.5:
            # Already JPEG compressed - check if pattern is natural
            if diff_range < 2.0:
                score = 60  # Very flat curve = suspicious
            else:
                score = 30  # Normal JPEG pattern
        else:
            # Not previously JPEG compressed (PNG/AI output)
            if diff_variance < 1.0:
                score = 65  # Uniform degradation = AI-like
            else:
                score = 40

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _saturation_analysis(img):
    """
    Saturation Distribution Analysis:
    AI-generated images often have unusual saturation patterns - either
    overly vibrant or unnaturally uniform saturation across the image.
    Real photos have natural saturation falloff and variation.
    """
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1].astype(np.float64)

        sat_mean = np.mean(saturation)
        sat_std = np.std(saturation)
        sat_kurtosis = _kurtosis(saturation.flatten())

        # Histogram analysis
        hist, _ = np.histogram(saturation, bins=50, range=(0, 255))
        hist = hist.astype(np.float64)
        hist /= (hist.sum() + 1e-8)

        # Entropy of saturation distribution
        non_zero = hist[hist > 0]
        sat_entropy = -np.sum(non_zero * np.log2(non_zero))

        score = 50

        # AI images often have high mean saturation (over-vibrant)
        if sat_mean > 130:
            score += 15
        elif sat_mean > 110:
            score += 8
        elif sat_mean < 40:
            score -= 5  # Low saturation = could be natural grayscale-ish

        # Very low saturation std = uniform coloring (AI-like)
        if sat_std < 30:
            score += 15
        elif sat_std < 50:
            score += 5
        elif sat_std > 80:
            score -= 10  # High variety = natural

        # Saturation entropy
        if sat_entropy < 3.0:
            score += 10  # Low entropy = concentrated, AI-like
        elif sat_entropy > 4.5:
            score -= 5  # High entropy = natural variety

        return min(100, max(0, score))

    except Exception:
        return 50.0


def _kurtosis(data):
    """Calculate excess kurtosis of a 1D array."""
    n = len(data)
    if n < 4:
        return 0
    mean = np.mean(data)
    std = np.std(data)
    if std == 0:
        return 0
    return np.mean(((data - mean) / std) ** 4) - 3


def get_detailed_report(image_path):
    """
    Generate a detailed forensic report with per-method breakdown.
    Can be used for a future 'detailed analysis' page.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.open(image_path)

    report = {
        'ela_score': _error_level_analysis(image_path, pil_img),
        'frequency_score': _frequency_domain_analysis(gray),
        'color_correlation_score': _color_channel_correlation(img),
        'texture_score': _texture_consistency_analysis(gray),
        'edge_score': _edge_coherence_analysis(gray),
        'noise_score': _noise_pattern_analysis(img, gray),
        'jpeg_ghost_score': _jpeg_ghost_detection(image_path, pil_img),
        'saturation_score': _saturation_analysis(img),
    }

    return report
