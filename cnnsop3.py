import numpy as np
import matplotlib.pyplot as plt

# Define the frame sequence (100 frames) representing a continuous video feed
frames = np.arange(0, 101)

# --- 1. Define Actual Human State (Ground Truth) ---
# Starts at 1.0 (Eye Open), dips to ~0.0 (Blink) at frame 25
actual_state = np.ones(101)
# Simulate the actual valid physical blink
actual_state[20:31] = 1.0 - np.sin(np.pi * (np.arange(11) / 10.0))

# --- 2. Define Standard CNN Prediction Probability ("Eye Open") ---
np.random.seed(99) # For reproducibility so the graph looks exactly the same every time
cnn_prob = actual_state.copy()

# Add minor, constant sensor noise to the baseline prediction
cnn_prob += np.random.normal(0, 0.03, 101)

# --- 3. Introduce Dynamic Noise Events (Occlusion/Blur) ---
# Scenario: User's eye is physically open (frames 60-85), but noise causes frame-by-frame confusion.
# Frame 62-65: Sudden hand occlusion (feature disappears, probability drops drastically)
cnn_prob[62:66] = [0.1, 0.2, 0.05, 0.15]
# Frame 70-82: Severe motion blur/light glitch (features are undefined, probability oscillates wildly)
wild_oscillations = np.random.uniform(0.1, 0.9, 13)
cnn_prob[70:83] = wild_oscillations

# Ensure probabilities mathematically stay between 0 and 1
cnn_prob = np.clip(cnn_prob, 0, 1)

# --- Plotting and Formatting ---
plt.figure(figsize=(12, 7))

# Plot the main lines
plt.plot(frames, actual_state, color='black', linewidth=3, label='Ground Truth (Actual Human State)')
plt.plot(frames, cnn_prob, color='#FF4500', linestyle='-', linewidth=2, alpha=0.9, label='Standard CNN Prediction Probability')

# --- Annotations & Alert Zones ---
# Alert Trigger Threshold (e.g., if probability < 0.3, the system assumes the eye is closed)
alert_threshold = 0.3
plt.axhline(y=alert_threshold, color='red', linestyle=':', linewidth=2, label='Alert Trigger Threshold')

# Define Alert Trigger Regions (simulated logic: alert if 2 consecutive frames drop below threshold)
alert_zone = np.zeros(101)
for i in range(1, 100):
    if cnn_prob[i] < alert_threshold and cnn_prob[i-1] < alert_threshold:
        alert_zone[i] = 1.05 # Place slightly above 1.0 for visual clarity

# Plot the red alert zones
plt.plot(frames, alert_zone, color='red', linewidth=10, alpha=0.3, label='Ergonomic Alert Issued')

# Shaded background regions to separate the events
plt.axvspan(18, 32, color='gray', alpha=0.1) # Actual Blink
plt.text(25, 0.9, '1. Valid Blink\n(System Accurate)\n\n\n\n\n\n', fontsize=10, fontweight='bold', ha='center', color='dimgray')

plt.axvspan(60, 85, color='orange', alpha=0.15) # Occlusion/Blur Noise
plt.text(72, 0.9, '2. Dynamic Noise Event\n(Hand Occlusion / Motion Blur)\n\n\n\n\n\n', fontsize=10, fontweight='bold', ha='center', color='darkorange')

# Text annotations pointing out the specific errors
plt.annotate('Erratic Oscillations\nNo Temporal Memory', xy=(72, 0.6), xytext=(85, 0.6), fontsize=9, color='#FF4500', arrowprops=dict(facecolor='#FF4500', shrink=0.05, width=1, headwidth=5))
plt.annotate('False Alert Triggered\nby Noisy Frames', xy=(76, 1.05), xytext=(90, 1.15), fontsize=9, color='red', arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=5))

# Overall Graph Labels & Aesthetics
plt.title('Temporal Instability and Erratic Predictions Under Dynamic Noise', fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Time (Frames)', fontsize=12, fontweight='bold')
plt.ylabel('Prediction Probability ("Eye Open")', fontsize=12, fontweight='bold')
plt.ylim(-0.1, 1.3)
plt.xlim(0, 100)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper left', fontsize=8, framealpha=1)

plt.tight_layout()

# Save the plot as an image file
plt.savefig('temporal_instability_problem.png', dpi=300)

# Display the plot on the screen
plt.show()