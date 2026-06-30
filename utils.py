"""
Pixel-X v2: Advanced AI-Generated Image Detection Engine
=========================================================
Rebuilt from the ground up to detect modern AI generators
(Midjourney, Stable Diffusion, DALL-E, Flux, etc.)

Key detection signals based on latest research:
1. Radial Spectral Energy Distribution - AI underestimates high frequencies
2. Mid-High Frequency Deficit Analysis - diffusion model signature
3. Fractal Self-Similarity in Spectrum - periodic extension artifacts
4. Over-Smoothing Pattern Detection - background vs subject contrast
5. Skin Texture Anomaly (portrait-specific) - "poured on" skin
6. Vignette/Bokeh Uniformity - AI's perfect dark backgrounds
7. Local Noise Inconsistency - no real sensor noise pattern
8. Color Distribution Anomaly - unnatural color clustering
9. Sharpness Map Anomaly - hyper-sharpening artifacts
10. Statistical Moment Analysis - pixel distribution fingerprints

References:
- "Diffusion models underestimate high frequencies" (arxiv.org/abs/2210.14571)
- "Fractal spectral growth in AI images" (arxiv.org/html/2503.08484)
- "Radial energy distribution analysis" (arxiv.org/html/2507.02995)
- "Over-smoothing patterns in DMs" (arxiv.org/html/2511.19499)
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter
import os
import tempfile



def analyze_image(image_path):
    """
    Main analysis: runs all detection methods with calibrated weights.
    Returns: score (0-100, higher = more AI), verdict, variance, brightness
    """
    img = cv2.imread(image_path)
    if img is None:
        return 50, "Error: Could not read image", 0, 0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.open(image_path)

    scores = {}
    weights = {}

    # Core frequency-domain detectors (strongest signals per research)
    scores['spectral'] = _radial_spectral_analysis(gray)
    weights['spectral'] = 0.18

    scores['high_freq_deficit'] = _high_frequency_deficit(gray)
    weights['high_freq_deficit'] = 0.15

    scores['fractal_spectrum'] = _fractal_spectral_similarity(gray)
    weights['fractal_spectrum'] = 0.10

    # Spatial-domain detectors
    scores['oversmooth'] = _oversmoothing_detection(img, gray)
    weights['oversmooth'] = 0.12

    scores['sharpness_map'] = _sharpness_anomaly_detection(gray)
    weights['sharpness_map'] = 0.10

    scores['noise_inconsistency'] = _noise_inconsistency_analysis(gray)
    weights['noise_inconsistency'] = 0.10

    # Color and statistical detectors
    scores['color_anomaly'] = _color_distribution_anomaly(img)
    weights['color_anomaly'] = 0.08

    scores['statistical'] = _statistical_moment_analysis(img, gray)
    weights['statistical'] = 0.07

    # Scene-specific detectors
    scores['vignette'] = _vignette_uniformity_detection(gray)
    weights['vignette'] = 0.05

    scores['ela'] = _enhanced_ela(image_path, pil_img)
    weights['ela'] = 0.05

    # Weighted combination
    ai_probability = sum(scores[k] * weights[k] for k in scores)
    ai_probability = max(0, min(100, ai_probability))

    # Determine verdict
    if ai_probability >= 70:
        verdict = "AI-Generated \u274c (High Confidence)"
    elif ai_probability >= 55:
        verdict = "Likely AI-Generated \u26a0\ufe0f"
    elif ai_probability >= 42:
        verdict = "Uncertain \U0001f50d (Inconclusive)"
    elif ai_probability >= 28:
        verdict = "Likely Authentic \u2705"
    else:
        verdict = "Authentic \u2705 (High Confidence)"

    variance = float(np.var(img))
    mean_brightness = float(np.mean(gray))

    return int(ai_probability), verdict, variance, mean_brightness



def _radial_spectral_analysis(gray):
    """
    Radial Spectral Energy Distribution:
    AI images show characteristic energy distribution differences in the
    frequency domain. Real images have a natural 1/f power spectrum falloff,
    while AI images deviate significantly, especially in mid-high frequencies.
    
    Based on: arxiv.org/html/2507.02995 - radial energy distribution captures
    characteristic frequency artifacts in diffusion-generated images.
    """
    try:
        h, w = gray.shape
        # Zero-pad to power of 2 for cleaner FFT
        size = max(h, w)
        padded = np.zeros((size, size), dtype=np.float64)
        padded[:h, :w] = gray.astype(np.float64)

        # Compute FFT magnitude spectrum
        f_transform = np.fft.fft2(padded)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        # Avoid log(0)
        log_magnitude = np.log1p(magnitude)

        center = size // 2
        max_radius = center

        # Compute radial energy profile (energy at each radius)
        num_bins = 64
        radial_energy = np.zeros(num_bins)
        radial_counts = np.zeros(num_bins)

        y_coords, x_coords = np.mgrid[:size, :size]
        distances = np.sqrt((y_coords - center)**2 + (x_coords - center)**2)

        for i in range(num_bins):
            r_inner = i * max_radius / num_bins
            r_outer = (i + 1) * max_radius / num_bins
            mask = (distances >= r_inner) & (distances < r_outer)
            if np.any(mask):
                radial_energy[i] = np.mean(log_magnitude[mask])
                radial_counts[i] = np.sum(mask)

        # Natural images follow ~1/f power law (linear decay in log-log)
        # AI images deviate from this, especially in mid-high frequencies
        valid = radial_energy > 0
        if np.sum(valid) < 10:
            return 50.0

        # Fit linear regression to log-log (natural 1/f decay)
        x_vals = np.log1p(np.arange(num_bins)[valid])
        y_vals = radial_energy[valid]

        # Linear fit
        coeffs = np.polyfit(x_vals, y_vals, 1)
        fitted = np.polyval(coeffs, x_vals)
        residuals = y_vals - fitted

        # Mid-high frequency residuals (bins 20-50 out of 64)
        mid_high_start = int(num_bins * 0.3)
        mid_high_end = int(num_bins * 0.8)
        mid_high_residuals = residuals[mid_high_start:mid_high_end]

        # AI images show negative residuals in high freq (deficit)
        # and sometimes positive bumps at specific frequencies
        mean_residual = np.mean(mid_high_residuals)
        std_residual = np.std(residuals)

        # Negative mean = high freq deficit = AI signature
        if mean_residual < -0.5:
            score = 85
        elif mean_residual < -0.3:
            score = 72
        elif mean_residual < -0.15:
            score = 60
        elif mean_residual < 0:
            score = 50
        else:
            score = 30

        # Also check for unusual regularity in the residual pattern
        if std_residual < 0.2:
            score = min(100, score + 10)  # Too regular = AI

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _high_frequency_deficit(gray):
    """
    High-Frequency Deficit Analysis:
    Diffusion models systematically underestimate high-frequency content.
    Real camera images have sensor noise and natural textures that produce
    significant high-frequency energy. AI images are "too clean."
    
    Based on: arxiv.org/abs/2210.14571 - diffusion models tend to
    underestimate high frequencies due to their learning objective.
    """
    try:
        h, w = gray.shape
        gray_f = gray.astype(np.float64)

        # Multi-scale high-pass filtering
        # Laplacian captures high frequency content
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_energy = np.mean(np.abs(laplacian))

        # High-pass via Gaussian subtraction at multiple scales
        blur_3 = cv2.GaussianBlur(gray_f, (3, 3), 0.5)
        blur_7 = cv2.GaussianBlur(gray_f, (7, 7), 1.5)
        blur_15 = cv2.GaussianBlur(gray_f, (15, 15), 3.0)

        high_freq_1 = np.mean(np.abs(gray_f - blur_3))  # Very fine detail
        high_freq_2 = np.mean(np.abs(gray_f - blur_7))  # Fine detail
        mid_freq = np.mean(np.abs(blur_3 - blur_15))    # Mid-range texture

        # Ratio: AI images have low high_freq relative to mid_freq
        if mid_freq > 0:
            hf_to_mf_ratio = high_freq_1 / (mid_freq + 1e-8)
        else:
            hf_to_mf_ratio = 1.0

        # Also check the absolute high-frequency level
        # Real images typically: lap_energy > 15, high_freq_1 > 3
        score = 50

        # Laplacian energy thresholds
        if lap_energy < 5:
            score += 25  # Very smooth = AI
        elif lap_energy < 10:
            score += 18
        elif lap_energy < 15:
            score += 8
        elif lap_energy > 30:
            score -= 15  # Very textured = real

        # Ratio analysis
        if hf_to_mf_ratio < 0.3:
            score += 15  # Very low fine detail vs texture = AI
        elif hf_to_mf_ratio < 0.5:
            score += 8
        elif hf_to_mf_ratio > 1.0:
            score -= 10  # High fine detail = real sensor noise

        # Check if high freq is unnaturally uniform across image
        # (real images have varied high-freq from different textures)
        block_size = min(h, w) // 4
        hf_blocks = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = laplacian[i:i+block_size, j:j+block_size]
                hf_blocks.append(np.mean(np.abs(block)))

        if len(hf_blocks) > 2:
            hf_cv = np.std(hf_blocks) / (np.mean(hf_blocks) + 1e-8)
            if hf_cv > 1.5:
                # High variation between blocks - could be AI (sharp subject, smooth bg)
                score += 5
            elif hf_cv < 0.3:
                score += 10  # Unnaturally uniform = AI

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _fractal_spectral_similarity(gray):
    """
    Fractal Self-Similarity in the Spectrum:
    AI-generated images exhibit fractal-like spectral growth through
    periodic extension and low-pass filtering during generation.
    This creates self-similar patterns across different frequency bands.
    
    Based on: arxiv.org/html/2503.08484 - fractal spectral patterns
    """
    try:
        h, w = gray.shape
        size = min(h, w)
        # Crop to square for clean analysis
        crop = gray[:size, :size].astype(np.float64)

        f_transform = np.fft.fft2(crop)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.log1p(np.abs(f_shift))

        center = size // 2

        # Extract spectral energy at different "octave" bands
        # (each band is 2x the frequency of the previous)
        bands = []
        for scale in [4, 8, 16, 32]:
            r_inner = center // scale
            r_outer = center // (scale // 2) if scale > 4 else center
            if r_inner >= r_outer:
                continue

            y_coords, x_coords = np.mgrid[:size, :size]
            dist = np.sqrt((y_coords - center)**2 + (x_coords - center)**2)
            mask = (dist >= r_inner) & (dist < r_outer)

            if np.any(mask):
                band_energy = magnitude[mask]
                bands.append({
                    'mean': np.mean(band_energy),
                    'std': np.std(band_energy),
                    'hist': np.histogram(band_energy, bins=20)[0].astype(float)
                })

        if len(bands) < 3:
            return 50.0

        # Measure self-similarity between adjacent bands
        # AI images show higher cross-band similarity
        similarities = []
        for i in range(len(bands) - 1):
            h1 = bands[i]['hist'] / (bands[i]['hist'].sum() + 1e-8)
            h2 = bands[i+1]['hist'] / (bands[i+1]['hist'].sum() + 1e-8)
            # Bhattacharyya coefficient (1 = identical)
            similarity = np.sum(np.sqrt(h1 * h2))
            similarities.append(similarity)

        avg_similarity = np.mean(similarities)

        # AI images: high similarity (>0.85), real images: lower (<0.75)
        if avg_similarity > 0.90:
            score = 85
        elif avg_similarity > 0.85:
            score = 72
        elif avg_similarity > 0.80:
            score = 58
        elif avg_similarity > 0.75:
            score = 45
        else:
            score = 30

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _oversmoothing_detection(img, gray):
    """
    Over-Smoothing Pattern Detection:
    Diffusion models produce over-smoothing in low-detail regions (backgrounds)
    while maintaining sharp detail in subjects. This creates an unnatural
    contrast between smooth and detailed regions that real cameras don't produce.
    
    Also detects the "poured on" skin texture look of AI portraits.
    Based on: arxiv.org/html/2511.19499 - DMs enforce complete coverage
    resulting in over-smoothing patterns.
    """
    try:
        h, w = gray.shape
        gray_f = gray.astype(np.float64)

        # Compute local variance map (smoothness detector)
        kernel_size = 7
        local_mean = cv2.blur(gray_f, (kernel_size, kernel_size))
        local_sq_mean = cv2.blur(gray_f**2, (kernel_size, kernel_size))
        local_var = local_sq_mean - local_mean**2
        local_var = np.maximum(local_var, 0)

        # Classify regions
        very_smooth = local_var < 10    # Very smooth regions
        smooth = local_var < 50         # Smooth regions
        detailed = local_var > 200      # Highly detailed regions

        smooth_ratio = np.sum(very_smooth) / local_var.size
        detail_ratio = np.sum(detailed) / local_var.size

        # AI characteristic: large smooth regions + sharp detailed regions
        # (extreme contrast between the two)
        smooth_detail_contrast = smooth_ratio * detail_ratio * 100

        # Also measure the transition between smooth and detailed
        # AI has abrupt transitions; real photos have gradual ones
        var_gradient = cv2.Sobel(local_var, cv2.CV_64F, 1, 0, ksize=5)
        var_gradient_y = cv2.Sobel(local_var, cv2.CV_64F, 0, 1, ksize=5)
        var_grad_mag = np.sqrt(var_gradient**2 + var_gradient_y**2)

        # Sharp transitions in local variance = AI-like
        sharp_transitions = np.mean(var_grad_mag)

        score = 40  # Start slightly below neutral

        # High smooth ratio with significant detail = AI portrait style
        if smooth_ratio > 0.4 and detail_ratio > 0.05:
            score += 25
        elif smooth_ratio > 0.3 and detail_ratio > 0.03:
            score += 15
        elif smooth_ratio > 0.5:
            score += 12  # Very smooth overall = AI

        # Sharp variance transitions
        if sharp_transitions > 50:
            score += 12
        elif sharp_transitions > 30:
            score += 6

        # Check for the "perfect dark background" AI signature
        # (large very dark uniform regions)
        dark_pixels = np.sum(gray < 30) / gray.size
        if dark_pixels > 0.25:
            # Large dark background - common in AI portraits
            dark_region = gray[gray < 30]
            if len(dark_region) > 100:
                dark_std = np.std(dark_region.astype(float))
                if dark_std < 8:
                    score += 15  # Unnaturally uniform dark background
                elif dark_std < 12:
                    score += 8

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _sharpness_anomaly_detection(gray):
    """
    Sharpness Map Anomaly Detection:
    AI images often show hyper-sharpened details (eyes, hair strands, wrinkles)
    that exceed what any real camera/lens can produce. The local sharpness
    distribution is unnatural - too much micro-contrast in subject areas.
    """
    try:
        h, w = gray.shape
        gray_f = gray.astype(np.float64)

        # Compute sharpness via Laplacian variance in local blocks
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)

        block_size = 32
        sharpness_values = []

        for i in range(0, h - block_size, block_size // 2):
            for j in range(0, w - block_size, block_size // 2):
                block = laplacian[i:i+block_size, j:j+block_size]
                sharpness_values.append(np.var(block))

        if len(sharpness_values) < 10:
            return 50.0

        sharpness_values = np.array(sharpness_values)

        # Statistics of the sharpness distribution
        sharp_mean = np.mean(sharpness_values)
        sharp_std = np.std(sharpness_values)
        sharp_max = np.max(sharpness_values)
        sharp_kurtosis = _kurtosis(sharpness_values)

        # Ratio of max sharpness to mean (hyper-sharpening indicator)
        if sharp_mean > 0:
            sharp_ratio = sharp_max / sharp_mean
        else:
            sharp_ratio = 1.0

        score = 45

        # Very high max-to-mean ratio = hyper-sharpened regions (AI)
        if sharp_ratio > 50:
            score += 25
        elif sharp_ratio > 30:
            score += 18
        elif sharp_ratio > 15:
            score += 10
        elif sharp_ratio < 5:
            score -= 10  # Uniformly sharp/unsharp = more natural

        # High kurtosis in sharpness = extreme peaks (AI hyper-detail)
        if sharp_kurtosis > 15:
            score += 12
        elif sharp_kurtosis > 8:
            score += 6
        elif sharp_kurtosis < 2:
            score -= 5  # Normal distribution = real

        # Check if there are extremely sharp blocks (AI micro-contrast)
        extreme_sharp = np.sum(sharpness_values > sharp_mean + 3 * sharp_std)
        extreme_ratio = extreme_sharp / len(sharpness_values)
        if extreme_ratio > 0.05:
            score += 10  # Too many hyper-sharp blocks

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _noise_inconsistency_analysis(gray):
    """
    Local Noise Inconsistency Analysis:
    Real cameras produce consistent sensor noise across the image (modulated
    by brightness). AI images either lack noise entirely or have inconsistent
    noise patterns that don't follow real sensor physics.
    """
    try:
        h, w = gray.shape
        gray_f = gray.astype(np.float64)

        # Extract noise residual using median filter (preserves edges better)
        denoised = cv2.medianBlur(gray, 5)
        noise = gray_f - denoised.astype(np.float64)

        # Analyze noise in blocks grouped by brightness
        block_size = 32
        brightness_noise_pairs = []

        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block_gray = gray_f[i:i+block_size, j:j+block_size]
                block_noise = noise[i:i+block_size, j:j+block_size]
                brightness_noise_pairs.append((
                    np.mean(block_gray),
                    np.std(block_noise)
                ))

        if len(brightness_noise_pairs) < 10:
            return 50.0

        pairs = np.array(brightness_noise_pairs)
        brightnesses = pairs[:, 0]
        noise_levels = pairs[:, 1]

        # In real cameras: noise increases with brightness (photon noise)
        # Check correlation between brightness and noise
        if np.std(brightnesses) > 0 and np.std(noise_levels) > 0:
            correlation = np.corrcoef(brightnesses, noise_levels)[0, 1]
        else:
            correlation = 0

        # Overall noise level
        mean_noise = np.mean(noise_levels)
        noise_cv = np.std(noise_levels) / (mean_noise + 1e-8)

        score = 45

        # Very low noise = AI (no sensor)
        if mean_noise < 1.0:
            score += 30
        elif mean_noise < 2.0:
            score += 20
        elif mean_noise < 3.5:
            score += 10
        elif mean_noise > 6.0:
            score -= 10  # Real camera noise

        # No correlation between brightness and noise = AI
        # (real cameras have brightness-dependent noise)
        if abs(correlation) < 0.1:
            score += 12
        elif abs(correlation) < 0.2:
            score += 5
        elif correlation > 0.4:
            score -= 8  # Natural photon noise pattern

        # Very uniform noise across blocks = AI
        if noise_cv < 0.3:
            score += 8
        elif noise_cv > 0.8:
            score -= 5  # Natural variation

        return min(100, max(0, score))
    except Exception:
        return 50.0


def _color_distribution_anomaly(img):
    """
    Color Distribution Anomaly Detection:
    AI generators produce images with unnatural color clustering.
    The HSV histogram shows unusual peaks and the color gamut usage
    differs from real photographs.
    """
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0].flatten().astype(np.float64)
        s_channel = hsv[:, :, 1].flatten().astype(np.float64)
        v_channel = hsv[:, :, 2].flatten().astype(np.float64)

        # Hue histogram analysis
        h_hist, _ = np.histogram(h_channel, bins=36, range=(0, 180))
        h_hist_norm = h_hist.astype(np.float64) / (h_hist.sum() + 1e-8)

        # Color concentration: how many bins hold most of the color
        sorted_bins = np.sort(h_hist_norm)[::-1]
        cumsum = np.cumsum(sorted_bins)
        bins_for_80 = np.searchsorted(cumsum, 0.8) + 1  # Bins needed for 80% of pixels

        # AI images often have very concentrated color palettes
        # (fewer hue values dominate)
        score = 45

        if bins_for_80 <= 3:
            score += 20  # Very concentrated = AI-like
        elif bins_for_80 <= 5:
            score += 12
        elif bins_for_80 >= 15:
            score -= 10  # Wide color range = natural

        # Saturation analysis
        sat_mean = np.mean(s_channel)
        sat_std = np.std(s_channel)

        # AI images tend to have higher, more uniform saturation
        if sat_mean > 120 and sat_std < 50:
            score += 15  # High uniform saturation = AI
        elif sat_mean > 100 and sat_std < 40:
            score += 10

        # Value (brightness) bimodality check
        # AI portraits often have bimodal V distribution (dark bg + bright subject)
        v_hist, _ = np.histogram(v_channel, bins=50, range=(0, 255))
        v_hist_smooth = np.convolve(v_hist, np.ones(3)/3, mode='same')

        # Count peaks in value histogram
        peaks = 0
        for i in range(1, len(v_hist_smooth) - 1):
            if v_hist_smooth[i] > v_hist_smooth[i-1] and v_hist_smooth[i] > v_hist_smooth[i+1]:
                if v_hist_smooth[i] > np.mean(v_hist_smooth) * 1.5:
                    peaks += 1

        if peaks >= 2:
            score += 8  # Bimodal brightness = AI portrait style

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _statistical_moment_analysis(img, gray):
    """
    Statistical Moment Analysis:
    Higher-order statistical moments of pixel distributions reveal AI
    fingerprints. AI generators produce images with specific skewness
    and kurtosis patterns that differ from real photographs.
    """
    try:
        gray_f = gray.flatten().astype(np.float64)

        # Compute moments
        mean_val = np.mean(gray_f)
        std_val = np.std(gray_f)

        if std_val == 0:
            return 50.0

        normalized = (gray_f - mean_val) / std_val
        skewness = np.mean(normalized**3)
        kurtosis = np.mean(normalized**4) - 3  # Excess kurtosis

        # Per-channel analysis
        b, g, r = cv2.split(img)
        channel_kurtoses = []
        for ch in [b, g, r]:
            ch_f = ch.flatten().astype(np.float64)
            ch_std = np.std(ch_f)
            if ch_std > 0:
                ch_norm = (ch_f - np.mean(ch_f)) / ch_std
                ch_kurt = np.mean(ch_norm**4) - 3
                channel_kurtoses.append(ch_kurt)

        # AI images tend to have:
        # - Negative kurtosis (platykurtic - "flatter" distribution, fewer extremes)
        # - More symmetric (lower |skewness|)
        # - Very consistent kurtosis across channels
        score = 45

        if kurtosis < -0.5:
            score += 15  # Platykurtic = AI tends to fill values more uniformly
        elif kurtosis < 0:
            score += 8
        elif kurtosis > 2:
            score -= 8  # Leptokurtic = real photos with high dynamic range

        # Low skewness = symmetric distribution (AI-like)
        if abs(skewness) < 0.2:
            score += 10
        elif abs(skewness) < 0.5:
            score += 5
        elif abs(skewness) > 1.0:
            score -= 5  # Asymmetric = natural lighting

        # Cross-channel kurtosis consistency
        if len(channel_kurtoses) == 3:
            kurt_std = np.std(channel_kurtoses)
            if kurt_std < 0.3:
                score += 8  # Too consistent across channels = AI
            elif kurt_std > 1.5:
                score -= 5  # Natural variation

        return min(100, max(0, score))
    except Exception:
        return 50.0


def _vignette_uniformity_detection(gray):
    """
    Vignette/Background Uniformity Detection:
    AI generators (especially Midjourney) love producing images with
    perfectly smooth dark vignettes and uniform backgrounds that are
    physically impossible with real lenses.
    """
    try:
        h, w = gray.shape
        gray_f = gray.astype(np.float64)

        # Check corners vs center brightness difference
        corner_size = min(h, w) // 6
        corners = [
            gray_f[:corner_size, :corner_size],
            gray_f[:corner_size, -corner_size:],
            gray_f[-corner_size:, :corner_size],
            gray_f[-corner_size:, -corner_size:]
        ]
        center_region = gray_f[h//3:2*h//3, w//3:2*w//3]

        corner_mean = np.mean([np.mean(c) for c in corners])
        center_mean = np.mean(center_region)
        corner_std = np.mean([np.std(c) for c in corners])

        # Vignette strength
        vignette_strength = center_mean - corner_mean

        score = 40

        # Strong vignette with very uniform (low std) corners = AI
        if vignette_strength > 60 and corner_std < 15:
            score += 30  # Perfect AI vignette
        elif vignette_strength > 40 and corner_std < 20:
            score += 20
        elif vignette_strength > 30 and corner_std < 25:
            score += 12

        # Check if dark regions form a smooth radial gradient (AI-like)
        # vs natural uneven darkness
        y_coords, x_coords = np.mgrid[:h, :w]
        dist_from_center = np.sqrt(
            ((y_coords - h/2) / (h/2))**2 +
            ((x_coords - w/2) / (w/2))**2
        )

        # Correlate brightness with distance from center
        flat_dist = dist_from_center.flatten()
        flat_bright = gray_f.flatten()

        # Sample for speed
        sample_size = min(50000, len(flat_dist))
        indices = np.random.choice(len(flat_dist), sample_size, replace=False)
        corr = np.corrcoef(flat_dist[indices], flat_bright[indices])[0, 1]

        # Strong negative correlation = radial vignette
        if corr < -0.6:
            score += 10  # Very strong radial darkening
        elif corr < -0.4:
            score += 5

        return min(100, max(0, score))
    except Exception:
        return 50.0



def _enhanced_ela(image_path, pil_img):
    """
    Enhanced Error Level Analysis:
    Re-save at multiple quality levels and analyze the error pattern.
    AI images show very uniform ELA since they were never JPEG compressed
    by a real camera pipeline.
    """
    try:
        pil_rgb = pil_img.convert('RGB')
        original_arr = np.array(pil_rgb).astype(np.float64)

        # Test at quality 85 (common camera quality)
        temp_path = tempfile.mktemp(suffix='.jpg')
        pil_rgb.save(temp_path, 'JPEG', quality=85)
        resaved = np.array(Image.open(temp_path)).astype(np.float64)

        ela_diff = np.abs(original_arr - resaved)
        ela_gray = np.mean(ela_diff, axis=2)  # Average across channels

        # ELA statistics
        ela_mean = np.mean(ela_gray)
        ela_std = np.std(ela_gray)
        ela_max = np.max(ela_gray)

        # Block-level ELA uniformity
        h, w = ela_gray.shape
        block_size = 32
        ela_block_means = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = ela_gray[i:i+block_size, j:j+block_size]
                ela_block_means.append(np.mean(block))

        ela_block_cv = np.std(ela_block_means) / (np.mean(ela_block_means) + 1e-8)

        score = 45

        # Very low ELA = image was never truly JPEG compressed (AI/PNG origin)
        if ela_mean < 2.0:
            score += 25
        elif ela_mean < 4.0:
            score += 15
        elif ela_mean < 6.0:
            score += 5
        elif ela_mean > 12.0:
            score -= 10  # High ELA = heavily compressed real photo

        # Very uniform ELA across blocks = AI
        if ela_block_cv < 0.4:
            score += 12
        elif ela_block_cv < 0.6:
            score += 5
        elif ela_block_cv > 1.2:
            score -= 8  # Varied = edited or natural

        try:
            os.remove(temp_path)
        except OSError:
            pass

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
    """Generate detailed per-method scores for the UI breakdown."""
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pil_img = Image.open(image_path)

    report = {
        'spectral_score': _radial_spectral_analysis(gray),
        'high_freq_score': _high_frequency_deficit(gray),
        'fractal_score': _fractal_spectral_similarity(gray),
        'oversmooth_score': _oversmoothing_detection(img, gray),
        'sharpness_score': _sharpness_anomaly_detection(gray),
        'noise_score': _noise_inconsistency_analysis(gray),
        'color_score': _color_distribution_anomaly(img),
        'statistical_score': _statistical_moment_analysis(img, gray),
        'vignette_score': _vignette_uniformity_detection(gray),
        'ela_score': _enhanced_ela(image_path, pil_img),
    }

    return report
