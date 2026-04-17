import numpy as np
import matplotlib.pyplot as plt
from numba import jit
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

# --- 1. PARAMETERS ---
N = 50                  
dx = 1.0                
dt = 0.1                
steps_total = 5000      
alpha_concrete = 0.01   
alpha_grass = 0.05      

# --- 2. PHYSICS ENGINE (Finite Difference Method) ---
@jit(nopython=True)
def solve_heat(u, alpha_grid, dt, dx, steps):
    for _ in range(steps):
        u_new = u.copy()
        for i in range(1, N-1):
            for j in range(1, N-1):
                laplacian = (u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j])
                u_new[i,j] = u[i,j] + alpha_grid[i,j] * (dt / dx**2) * laplacian
        u = u_new
    return u

# --- 3. INITIALIZE SCENARIOS ---
u_a_init = np.full((N, N), 30.0)              
u_a_init[15:35, 15:35] = 50.0 # Standard Heat Load                 
alpha_grid_a = np.full((N, N), alpha_concrete)

u_b_init = u_a_init.copy()
alpha_grid_b = np.full((N, N), alpha_concrete)
alpha_grid_b[10:40, 10:40] = alpha_grass # Expanded Greenery zone

# --- 4. FINAL RESULTS CALCULATION ---
final_temp_a = solve_heat(u_a_init.copy(), alpha_grid_a, dt, dx, steps_total)
final_temp_b = solve_heat(u_b_init.copy(), alpha_grid_b, dt, dx, steps_total)

# --- 5. ANIMATION FOR DEMO VIDEO ---
# This section creates the video player in Colab
fig_anim, (ax_anim1, ax_anim2) = plt.subplots(1, 2, figsize=(12, 5))
u_curr_a = u_a_init.copy()
u_curr_b = u_b_init.copy()

def update(frame):
    global u_curr_a, u_curr_b
    # Advance simulation by 50 steps per frame
    u_curr_a = solve_heat(u_curr_a, alpha_grid_a, dt, dx, steps=50)
    u_curr_b = solve_heat(u_curr_b, alpha_grid_b, dt, dx, steps=50)
    
    ax_anim1.clear()
    ax_anim2.clear()
    
    im1 = ax_anim1.imshow(u_curr_a, cmap='hot', origin='lower', vmin=30, vmax=50)
    ax_anim1.set_title(f"Standard City: Step {frame*50}")
    
    im2 = ax_anim2.imshow(u_curr_b, cmap='hot', origin='lower', vmin=30, vmax=50)
    ax_anim2.set_title(f"Eco-Optimized: Step {frame*50}")
    
    return im1, im2

# Create animation (60 frames = 3000 steps)
ani = FuncAnimation(fig_anim, update, frames=60, interval=100, blit=True)
plt.close() # Prevents showing static plot before video

# DISPLAY VIDEO IN COLAB
display(HTML(ani.to_html5_video()))

# --- 6. FINAL ANALYSIS & RESULTS ---
avg_a, avg_b = np.mean(final_temp_a), np.mean(final_temp_b)
print(f"\n--- FINAL RESULTS AFTER {steps_total} STEPS ---")
print(f"Standard Avg Temp: {avg_a:.2f}°C")
print(f"Eco-Optimized Avg Temp: {avg_b:.2f}°C")
print(f"Total Temperature Reduction: {avg_a - avg_b:.2f}°C")
