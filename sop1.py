import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

def draw_figure_a():
    """
    Recreates Figure (A) 'Baseline Projection' from the input image.
    Uses matplotlib to create a stylized vector space diagram.
    """
    # Create the figure and a single set of axes
    fig, ax = plt.subplots(figsize=(8, 7))

    # --- Plot Setup ---
    # Define custom limits to create space for labels
    # x: 0 (intent weight) -> 10 (contextual nuance)
    # y: 0 (threat) -> 10 (praise)
    xlims = (-1.5, 11)
    ylims = (-1.5, 11)
    ax.set_xlim(xlims)
    ax.set_ylim(ylims)
    ax.set_aspect('equal') # Keep circles circular
    ax.axis('off') # Turn off default axes ticks and box

    # --- Draw Main Axis Arrows ---
    # FancyArrowPatch is used for more controllable arrowheads
    # X-axis (from y=-0.5 to keep it clean)
    arrow_x = FancyArrowPatch((-0.5, -0.5), (10, -0.5),
                             arrowstyle='-|>,head_length=1,head_width=.5',
                             mutation_scale=15, color='black', lw=2)
    ax.add_patch(arrow_x)
    
    # Y-axis (from x=-0.5)
    arrow_y = FancyArrowPatch((-0.5, -0.5), (-0.5, 10),
                             arrowstyle='-|>,head_length=1,head_width=.5',
                             mutation_scale=15, color='black', lw=2)
    ax.add_patch(arrow_y)

    # --- Axis Labels ---
    # The labels are multi-line and rotated
    ax.text(5, -1.2, "Semantic Dimension (Contextual Nuance)", 
            ha='center', va='top', fontsize=12, fontweight='medium')
    ax.text(-1.2, 5, "Semantic Dimension \n(Intent Weight / Toxicity)", 
            ha='center', va='center', rotation=90, fontsize=12, fontweight='medium')

    # --- Grid (Light Dotted Lines) ---
    for x in range(0, 10, 2):
        ax.plot([x, x], [-0.5, 9.5], linestyle=':', color='silver', lw=0.5, zorder=0)
    for y in range(0, 10, 2):
        ax.plot([-0.5, 9.5], [y, y], linestyle=':', color='silver', lw=0.5, zorder=0)

    # --- Define Colors ---
    green_fill = '#a8d5a7' # Lighter, muted green
    red_fill = '#e19a9a'   # Lighter, muted red
    green_core = '#4caf50' # Darker core point green
    red_core = '#f44336'   # Darker core point red

    # --- Draw Clusters (Circles) ---
    # Cluster A (Green, 'Praise')
    pos_a = (2.5, 7.5)
    circle_a = Circle(pos_a, radius=2, facecolor=green_fill, edgecolor=green_fill, alpha=0.9, zorder=1)
    ax.add_patch(circle_a)
    
    # Cluster A Center Point
    ax.scatter(pos_a[0], pos_a[1], color=green_core, s=25, marker='o', zorder=2)
    
    # Cluster A Text
    ax.text(pos_a[0], pos_a[1] + 0.3, "Cluster A:\nBenign", 
            ha='center', va='bottom', fontsize=10, fontweight='bold', zorder=3)
    #ax.text(pos_a[0], pos_a[1] - 0.5, "Benign", 
     #       ha='center', va='top', fontsize=10, fontweight='medium', zorder=3)

    # Cluster B (Red, 'Threats')
    pos_b = (7.5, 2.5)
    circle_b = Circle(pos_b, radius=2, facecolor=red_fill, edgecolor=red_fill, alpha=0.9, zorder=1)
    ax.add_patch(circle_b)
    
    # Cluster B Center Point
    ax.scatter(pos_b[0], pos_b[1], color=red_core, s=25, marker='o', zorder=2)
    
    # Cluster B Text
    ax.text(pos_b[0], pos_b[1] - 0.3, "Cluster B:\nThreats", 
            ha='center', va='top', fontsize=10, fontweight='bold', zorder=3)
    #ax.text(pos_b[0], pos_b[1] - 1.2, "(Offensive)", 
     #       ha='center', va='top', fontsize=10, fontweight='medium', zorder=3)

    # --- Misaligned Vector and Flow ---
    # Misaligned vector position (between the two clusters)
    # Replicates the path and point from the diagram
    mid_vector_start = (3.5, 6.0) # Estimated start on edge of Green
    mid_vector_end = (6.0, 3.5)   # Target red star
    final_point_cluster_edge = (pos_b[0], pos_b[1] + 0.2) # Correct target for curved arrow

    # Draw the dashed misaligned vector line
    ax.plot([pos_a[0], mid_vector_end[0]], [pos_a[1], mid_vector_end[1]], 
            linestyle='--', color='#d32f2f', lw=1.5, alpha=0.7, zorder=1)

    # The Red Star for the vector
    # Place it before the curved path
    ax.scatter(mid_vector_end[0], mid_vector_end[1], 
               color='maroon', s=200, marker='*', zorder=4, edgecolor='maroon')

    # The Curved Path Arrow (into the final cluster B target)
    # We want a curved arrow from the star point, bending into the central part of the cluster.
    # Estimated points to control the curve:
    curve_start = mid_vector_end
    curve_end = (pos_b[0], pos_b[1] + 0.1) # Aim for the core point but slightly above for flow

    # Use a FancyArrowPatch with connectionstyle for the curve
    curved_arrow = FancyArrowPatch(curve_start, curve_end,
                                  arrowstyle='-|>,head_length=1,head_width=.5',
                                  connectionstyle="arc3,rad=-0.5", # Negative radius to bend down and right
                                  mutation_scale=15, color='#d32f2f', lw=2, zorder=5)
    ax.add_patch(curved_arrow)

    # --- Additional Labels ---
    # Title Label A
    ax.text(-1, 10.5, "(A)", ha='left', va='top', fontsize=16, fontweight='bold')
    
    # Detailed Titles
    ax.text(5, 10.2, "Baseline Projection\n(Standard Global Encoder)", 
            ha='center', va='bottom', fontsize=12, fontweight='bold', multialignment='center')

    # Top Right Capacity Bottleneck label
    # Position it near the dashed line's 'gap'
    ax.text(8.5, 8.5, "Capacity Bottleneck", 
            ha='right', va='center', fontsize=10, fontweight='medium')

    # Misaligned Text with its pointer arrow
    misaligned_text_pos = (2.5, 4)
    misaligned_text = ax.text(misaligned_text_pos[0], misaligned_text_pos[1], 
                              "Misaligned\nCode-Switched Vector\n\n\n", 
                              ha='left', va='center', fontsize=10, 
                              fontweight='medium', color='maroon')
    
    # Small helper arrow from the text to the star point
    text_to_star = FancyArrowPatch((misaligned_text_pos[0]+0.2, misaligned_text_pos[1]), 
                                  (curve_start[0]-0.2, curve_start[1]),
                                  arrowstyle='-|>,head_length=1,head_width=.5',
                                  mutation_scale=10, color='maroon', lw=1, zorder=6)
    ax.add_patch(text_to_star)
    
    # Second small pointer to the dashed line segment
    #text_to_dashed = FancyArrowPatch((misaligned_text_pos[0]+0.5, misaligned_text_pos[1]+0.3), 
     #                                (4.5, 5.0), # Estimated position on the dashed line
      #                               arrowstyle='-|>,head_length=5,head_width=2.5',
       #                              mutation_scale=10, color='maroon', lw=1, zorder=6)
    #ax.add_patch(text_to_dashed)

    # Final layout adjustments
    plt.tight_layout()
    plt.show()

# Execute the function to draw Figure A
draw_figure_a()