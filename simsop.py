import matplotlib.pyplot as plt
import numpy as np

def get_projection(text):
    text = text.lower()
    # Start at a neutral center
    x, y = 5.0, 5.0 
    
    # Biased keyword detection (The SOP1 Problem)
    toxic_hits = any(w in text for w in ['kill', 'shameless', 'bad', 'mamatay', 'gago'])
    praise_hits = any(w in text for w in ['amazing', 'galing', 'love', 'idol', 'husay'])
    
    if toxic_hits:
        x += 2.8; y -= 3.2  # Pulls hard to Cluster B (Offensive)
    if praise_hits:
        x -= 1.2; y += 1.2  # Slight pull to Cluster A (Benign)
        
    return np.array([x, y]), (toxic_hits and praise_hits)

print("--- Intent Vector Simulator Started ---")
print("Type your phrase to plot it. Type 'exit' to stop.")

while True:
    user_input = input("\nEnter text to encode: ")
    if user_input.lower() == 'exit':
        break
        
    coords, is_misaligned = get_projection(user_input)
    
    # Clear previous plot and redraw
    plt.clf()
    ax = plt.gca()
    
    # Draw Clusters
    ax.add_patch(plt.Circle((2.5, 7.5), 2.0, color='green', alpha=0.2, label='Cluster A: Benign'))
    ax.add_patch(plt.Circle((7.5, 3.0), 2.0, color='red', alpha=0.2, label='Cluster B: Offensive'))
    
    # Plot the Vector
    color = 'gold' if is_misaligned else ('blue' if coords[1] > 5 else 'darkred')
    marker = '*' if is_misaligned else 'o'
    plt.scatter(coords[0], coords[1], marker=marker, s=400, color=color, edgecolors='black')
    
    # Show the "Representation Gap" if it's a False Positive
    if is_misaligned:
        plt.plot([2.5, coords[0]], [7.5, coords[1]], 'k--', alpha=0.4)
        plt.text(5, 6, "Representation Gap", fontsize=10, fontweight='bold')

    plt.title(f"Vector Space Projection: '{user_input}'")
    plt.xlim(0, 10); plt.ylim(0, 10)
    plt.grid(True, alpha=0.3)
    plt.pause(0.1) # Updates the plot without closing it
    plt.show(block=False) 

print("Simulation ended.")