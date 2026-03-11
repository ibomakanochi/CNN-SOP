import numpy as np
import matplotlib.pyplot as plt

# Create the figure with two subplots strictly illustrating the problems from the SOP
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

### --- Plot 1: Spatial Feature Distortions (Simulating Chen & Liu, Li et al., Srivastava) ---
pixels = np.arange(0, 100)

# The ground-truth structural features of an eye (Sclera -> Pupil -> Sclera)
true_features = np.ones(100) * 0.6
true_features[40:60] = 0.2  # The dark pupil/iris region

# Injecting the localized environmental noise described in the SOP
shadow_gradient = np.linspace(0.9, 0.1, 100) # "Latent bias" in low-light (Chen & Liu, 2024)
specular_reflection = np.zeros(100)
specular_reflection[48:52] = 1.0 # "Specular reflection on the cornea" (Li et al., 2025)
hf_noise = np.random.normal(0, 0.05, 100) # "High-frequency perturbations" (Srivastava et al., 2022)

# The raw optical signal captured by the camera
raw_signal = (true_features * shadow_gradient) + specular_reflection + hf_noise

# The flawed baseline: Standard Global Normalization
# This formula highlights why specular reflection crushes the rest of the data
global_norm = (raw_signal - raw_signal.min()) / (raw_signal.max() - raw_signal.min())

ax1.plot(pixels, global_norm, color='#d62828', linewidth=2, label='Degraded Signal (Global Normalization)')
ax1.axvspan(40, 60, color='gray', alpha=0.2, label='Actual Pupil/Iris Region')

# Annotations pointing out the specific failures
ax1.annotate('Specular Reflection Spike\n(Crushes surrounding contrast)', 
             xy=(50, 1.0), xytext=(10, 0.85),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6), fontsize=9)
ax1.annotate('Features Lost to\nShadow Gradient', 
             xy=(85, 0.2), xytext=(65, 0.4),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6), fontsize=9)

ax1.set_title('Spatial Feature Misalignment', fontsize=12, fontweight='bold')
ax1.set_xlabel('Pixel Position Across Ocular Region', fontsize=10)
ax1.set_ylabel('Normalized Intensity', fontsize=10)
ax1.legend(loc='lower left')
ax1.grid(True, alpha=0.3)


### --- Plot 2: Dynamic Lighting & False Positives (Simulating Khan, Tan & Wu) ---
frames = np.arange(0, 100)

# Ground truth: Eye is open, blinks in the middle, then opens
true_state = np.ones(100)
true_state[40:60] = 0.0 # Actual Blink Duration

# "Lighting volatility" (Tan & Wu, 2026) causing dynamic probability shifts
lighting_volatility = np.sin(frames * 0.08) * 0.25 
# Specular reflection simulating an "open eye" feature during a blink
glare_spike = np.zeros(100)
glare_spike[48:52] = 0.55

# The resulting CNN prediction score suffering from "feature degradation" (Khan et al., 2023)
cnn_prediction = true_state - lighting_volatility + glare_spike + np.random.normal(0, 0.06, 100)
cnn_prediction = np.clip(cnn_prediction, 0, 1)

ax2.plot(frames, cnn_prediction, color='#f77f00', linewidth=2, label='CNN "Open Eye" Prediction Score')
ax2.axhline(y=0.5, color='#003049', linestyle='--', linewidth=2, label='Static Threshold')
ax2.axvspan(40, 60, color='#e63946', alpha=0.15, label='Actual Blink Duration (Ground Truth)')

ax2.annotate('False Positive Triggered\nby Specular Reflection', 
             xy=(50, cnn_prediction[50]), xytext=(55, 0.75),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6),
             fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

ax2.set_title('Lighting Volatility Inducing False Positives', fontsize=12, fontweight='bold')
ax2.set_xlabel('Video Frame Number', fontsize=10)
ax2.set_ylabel('Predicted Probability (0=Closed, 1=Open)', fontsize=10)
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()