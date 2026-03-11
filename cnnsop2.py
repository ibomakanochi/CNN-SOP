import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# X-axis: 50 frames representing a short time window
frames = np.arange(0, 51)

# 1. Ground Truth (Solid Black)
# Starts at 100% openness, drops to ~40% around frame 25, back to 100%
gt = np.ones(51) * 100
# Create the mathematical dip for the micro-sleep
gt[15:36] = 100 - 60 * np.sin(np.pi * (np.arange(21) / 20.0))
# Smooth the curve to mimic natural biological movement
gt = gaussian_filter1d(gt, sigma=1.5)

# 2. Pre-Pooling Feature Map (Dotted Blue)
# Closely follows Ground Truth with minor environmental/sensor noise added
np.random.seed(42)
pre_pool = gt + np.random.normal(0, 2, 51)
pre_pool = np.clip(pre_pool, 0, 100)

# 3. Post Max-Pooling Output (Jagged Red Line)
# Simulates the pooling failure: stays artificially high and misses the dip
post_pool = np.ones(51) * 95 + np.random.normal(0, 2, 51)
# Drops slightly but misses the critical micro-sleep depth due to spatial compression
post_pool[18:33] = 95 - 15 * np.sin(np.pi * (np.arange(15) / 14.0)) + np.random.normal(0, 3, 15)
post_pool = np.clip(post_pool, 0, 100)

# --- Plotting and Formatting ---
plt.figure(figsize=(10, 6))
plt.plot(frames, gt, color='black', linewidth=3, label='Ground Truth (Actual Physical State)')
plt.plot(frames, pre_pool, color='blue', linestyle=':', linewidth=2.5, label='Pre-Pooling Feature Map')
plt.plot(frames, post_pool, color='red', linestyle='--', linewidth=2.5, label='Standard CNN (Post Max-Pooling)')

# Graph Labels & Aesthetics
plt.title('Aperture Resolution Loss During a Micro-Sleep Event', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Time (Frames)', fontsize=12, fontweight='bold')
plt.ylabel('Eye Openness (%)', fontsize=12, fontweight='bold')
plt.ylim(0, 110)
plt.xlim(0, 50)
plt.grid(True, linestyle='--', alpha=0.6)

# Highlight the specific micro-sleep region
plt.axvspan(15, 35, color='gray', alpha=0.15)
plt.text(25, 15, 'Micro-Sleep Event\n(Partial Blink)', horizontalalignment='center', fontsize=11, color='dimgray', fontweight='bold')

plt.legend(loc='lower left', fontsize=11)
plt.tight_layout()

# Save the plot
plt.savefig('max_pooling_problem.png', dpi=300)

# Display the plot on the screen
plt.show()