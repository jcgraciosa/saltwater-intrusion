# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: glob-eval-test
#     language: python
#     name: python3
# ---

# %%
import underworld3 as uw
import sympy
import numpy as np
import math
import os

import argparse


# parser = argparse.ArgumentParser()
# parser.add_argument('-i', "--idx", type=int, default=0)
# parser.add_argument('-p', "--prev", type=int, default=0)  # 0 = no previous run, 1 = continue from previous
# args = parser.parse_args()

# idx = args.idx
# prev = args.prev
idx = 0
prev = 0


# %%
import sys
sys.float_info

# %% [markdown]
# ### Henry problem with manual non-dimensionalization

# %%
res     = 32

Cdeg    = 3     # concentration degree
Hdeg    = 2     # pressure degree
Qdeg    = 2     # velocity degree 
order   = 1     # order
tol     = 1e-6


Hcont    = True      # velocity is continuous?
maxsteps = 200
make_gif = True      # save concentration frames and assemble into a GIF at the end
gif_every = 5        # capture a frame every N steps


# model parameters - dimensionalized 
Hright_dim      = 1.    # head at the right boundary - constant since head is a function of pos
width_dim       = 3.        # meters - width
height_dim      = 1.        # meters - height with extra 0.2 for setting flow condition
flow_rate_dim   = 6.6e-5    # meter^2/second - original
#flow_rate_dim   = 0.5 * flow_rate_dim
perm_dim        = 1.0204e-9 # meter^2
porosity_dim    = 0.35      # unitless - porosity 
fresh_dens_dim  = 1000      # kg/m^3 - freshwater density
salt_dens_dim   = 1025      # kg/m^3 - saltwater density 
grav_dim        = 9.81      # m/s^2 - gravity
dyn_visc_dim    = 1e-3      # Pa.s - dynamic viscosity
mol_diff_dim    = 18.86e-6  # meters^2/s - molecular diffusion coefficient

u = uw.scaling.units

# %%
Ctarg   = 5.

outfile = f"Henry_run{idx}"
outdir  = f"./output/Henry_res{res}_Cdeg{Cdeg}_Hdeg{Hdeg}_Vdeg{Qdeg}_order{order}_Ctarg{Ctarg}_tol{tol}"


# %%
if prev == 0:
    prev_idx = 0
    infile = None
else:
    prev_idx = int(idx) - 1
    infile = f"Henry_run{prev_idx}"

if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok=True)


# %%
# calculate the head gradient to get the desired flow rate
Hdiff_dim = (width_dim * u.meter) * (dyn_visc_dim * u.pascal * u.second) * (flow_rate_dim * u.meter / u.second)/((fresh_dens_dim * u.kilogram / u.meter**3) * (grav_dim * u.meter / u.second**2) * (perm_dim * u.meter**2))
print(Hdiff_dim.to_base_units())
Hdiff_dim = Hdiff_dim.magnitude

# %%
# non-dimensionalization constants
y0 = Hright_dim
x0 = y0
h0 = y0
q0 = fresh_dens_dim * grav_dim * perm_dim / dyn_visc_dim
t0 = y0**2/mol_diff_dim
Pe = q0 * y0 / mol_diff_dim
Pe_eff = Pe / porosity_dim

print("NON-DIMENSIONALIZATION CONSTANTS:")
print(f"y0: {y0}")
print(f"x0: {x0}")
print(f"h0: {h0}")
print(f"q0: {q0:.6f}")
print(f"t0: {t0:.6f}")
print(f"Peclet: {Pe:.6f}")
print(f"Effective Peclet: {Pe_eff:.6f}")

# %%
width_nd        = width_dim / x0
height_nd       = height_dim / y0

Hleft_dim       = Hright_dim + Hdiff_dim  
Hleft_nd        = Hleft_dim / h0
Hright_nd       = Hright_dim / h0
    
print(f"width dim: {width_dim}; width non-dim: {width_nd}")
print(f"height dim: {height_dim}; height non-dim: {height_nd}")
print(f"Hleft dim: {Hleft_dim}; Hleft non-dim: {Hleft_nd}")
print(f"Hright dim: {Hright_dim}; Hleft non-dim: {Hright_nd}")

# %%
# # create mesh
minX, maxX = 0, width_nd
minY, maxY = 0, height_nd

meshbox = uw.meshing.UnstructuredSimplexBox(minCoords = (minX, minY),
                                            maxCoords = (maxX, maxY),
                                            cellSize  = 1./res,
                                            regular   = False,
                                            qdegree   = 3
                                        )

# %%
meshbox.get_min_radius()

# %%
if uw.mpi.size == 1 and uw.is_notebook:

    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)

    pl = pv.Plotter(window_size=(1000, 750))

    # point sources at cell centres for streamlines

    points = np.zeros((meshbox._centroids.shape[0], 3))
    points[:, 0] = meshbox._centroids[:, 0]
    points[:, 1] = meshbox._centroids[:, 1]
    point_cloud = pv.PolyData(points)

    pl.add_mesh(pvmesh,
                edge_color="Black",
                show_edges=True,
                show_scalar_bar=False)

    pl.show()

# %%
meshbox.view()

# %%
# create mesh variables
q_soln = uw.discretisation.MeshVariable("Q", meshbox, meshbox.dim, degree = Qdeg)
h_soln = uw.discretisation.MeshVariable("H", meshbox, 1, degree = Hdeg, continuous = Hcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree = Cdeg)

# %%
if infile is None:
    pass
else:
    q_soln.read_timestep(data_filename = infile, data_name = "Q", index = maxsteps, outputPath = outdir)
    h_soln.read_timestep(data_filename = infile, data_name = "H", index = maxsteps, outputPath = outdir)
    c_soln.read_timestep(data_filename = infile, data_name = "C", index = maxsteps, outputPath = outdir)


# %%
# define expression for density as a function of concentration

rho_expr = fresh_dens_dim + (salt_dens_dim - fresh_dens_dim) * c_soln.sym[0]

rho_expr

# %% [markdown]
# $$
# \color{Green}{\underbrace{ \Bigl[  S_s \frac{\partial h}{\partial t} \Bigr]}_{\dot{\mathbf{f}}}} -
# \nabla \cdot
#         \color{Blue}{\underbrace{\Bigl[ \boldsymbol\kappa \nabla h  - \boldsymbol{s}\Bigr]}_{\mathbf{F}}} =
#         \color{Maroon}{\underbrace{\Bigl[ W \Bigl] }_{\mathbf{f}}}
# $$

# %%
darcy_solver = uw.systems.SteadyStateDarcy(mesh    = meshbox, 
                                           h_Field = h_soln, 
                                           v_Field = q_soln, 
                                           verbose = True)

darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

# %%
x, y = meshbox.N.x, meshbox.N.y 

effective_perm = 1.
grav_term = (rho_expr - fresh_dens_dim) / fresh_dens_dim

print(f"Effective permeability: {effective_perm}")

# %%
grav_term

# %%
# positive K: DarcyFlowModel internally negates permeability (flux = -K(∇h - s))
darcy_solver.constitutive_model.Parameters.permeability = effective_perm
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T

darcy_solver.tolerance = tol

x, y = meshbox.N.x, meshbox.N.y

# Left: freshwater inflow flux (Neumann BC) — original Henry formulation
q_left_nd = flow_rate_dim / (height_dim * q0)
darcy_solver.add_natural_bc(q_left_nd, "Left")

# Right: hydrostatic seawater head (Dirichlet, varies with y)
h_right_nd = (salt_dens_dim / fresh_dens_dim) * (height_nd - y) + y
darcy_solver.add_dirichlet_bc([h_right_nd], "Right")

# Top/Bottom: no flow
darcy_solver.add_natural_bc(0., "Top")
darcy_solver.add_natural_bc(0., "Bottom")

darcy_solver._v_projector.smoothing = 0.

darcy_solver.petsc_options.setValue("snes_monitor", None)


# %%
display(darcy_solver.constitutive_model.Parameters.permeability.sym)
display(darcy_solver.constitutive_model.Parameters.s.sym)

# %%
x, y = meshbox.N.x, meshbox.N.y  

# sympy.Piecewise((1e-10 * 35, x <= (minX + eps_pos)),
#                             (1e-10 * Aval, x >= (maxX - eps_pos)),
#                             (1e-10 * Aval, y <= (minY + eps_pos)),
#                             (1e-10 * Aval, y >= (maxY - eps_pos)),
#                             (0, True))

# test_c_expr = sympy.Piecewise( (1.0, (x >= 0.40 * width_nd) & (x <= 0.60 * width_nd) & (y >= 0.4 * height_nd) & (y <= 0.6 * height_nd)),
#                 (0, True))

# with meshbox.access(c_soln):
#     c_soln.data[...] = uw.function.evaluate(test_c_expr, c_soln.coords).reshape(-1, 1)

# %%
adv_diff_solver = uw.systems.AdvDiffusionSLCN(mesh          = meshbox,
                                              u_Field       = c_soln,
                                              V_fn          = Pe_eff * q_soln.sym,
                                              order         = order,
                                              monotone_mode = "clamp",
                                              verbose       = True
                                             )
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel


# %%
# TODO: verify the form of diffusion coefficient
adv_diff_solver.constitutive_model.Parameters.diffusivity = 1.

adv_diff_solver.tolerance = tol
adv_diff_solver.add_dirichlet_bc(0., "Left")
adv_diff_solver.add_dirichlet_bc(1., "Right")  # fixed C=1 (Henry 1964 / Segol 1975); future: mixed outflow where exiting flow carries local C

# %%
display(adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
# calculate dt based on non-dimensionalized values
# V_fn = Pe_eff * q, so the effective advection velocity is Pe_eff * q_max
v_max_nd = Pe_eff * float(q_left_nd)
dt_diff  = meshbox.get_min_radius()**2 / (2 * 1.0)
dt_adv   = Ctarg * meshbox.get_min_radius() / v_max_nd

print(f"Effective max velocity (Pe_eff * q_left): {v_max_nd:.4f}")
print(f"Diffusion dt: {dt_diff:.6f}")
print(f"Advection dt: {dt_adv:.6f}")
print(f"Advection / Diffusion : {dt_adv/dt_diff:.3f}")

# %%
dt_use = dt_adv
print(f"Will use dt: {dt_use:.6f}")

# %%
def v_rms(mesh = meshbox, v_solution = q_soln):
    v_rms = math.sqrt(uw.maths.Integral(meshbox, v_solution.fn.dot(v_solution.fn)).evaluate())
    return v_rms

def compute_dt(q_soln, Pe_eff, min_radius, Ctarg):
    from mpi4py import MPI
    v_mag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    # Use 99th percentile rather than absolute max to avoid corner/projection spikes
    v_rep_local = float(np.percentile(v_mag, 99)) if len(v_mag) > 0 else 0.0
    v_rep = MPI.COMM_WORLD.allreduce(v_rep_local, op=MPI.MAX)
    if v_rep == 0.0:
        return dt_diff
    return Ctarg * min_radius / (Pe_eff * v_rep)

# %% [markdown]
# #### Initial solves

# %%
darcy_solver.solve()
dt_use = compute_dt(q_soln, Pe_eff, meshbox.get_min_radius(), Ctarg)

# %%
adv_diff_solver.solve(timestep = dt_use, zero_init_guess = False, verbose = False)

# %%
tot_time = 0
save_every = 10  # write checkpoint every N steps
gif_frames = []  # will hold frame file paths if make_gif is True

# %%
nx_gif, ny_gif = 200, 100
x_gif = np.linspace(minX, maxX, nx_gif)
y_gif = np.linspace(minY, maxY, ny_gif)
xx_gif, yy_gif = np.meshgrid(x_gif, y_gif)
xy_gif = np.column_stack([xx_gif.ravel(), yy_gif.ravel()])

# %%
for i in range(maxsteps):

    adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)
    darcy_solver.solve(verbose = False)

    vrms = v_rms()
    tot_time += dt_use

    v_mag_diag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    dt_use = compute_dt(q_soln, Pe_eff, meshbox.get_min_radius(), Ctarg)

    if uw.mpi.rank == 0:
        print(f"Iteration {i}; vrms {vrms:.4e}; v99 {np.percentile(v_mag_diag,99):.4e}; vmax {v_mag_diag.max():.4e}; dt {dt_use:.2e}; t* {tot_time:.4f}")

    if make_gif and uw.mpi.rank == 0 and (i % gif_every == 0 or i == maxsteps - 1):
        import matplotlib.pyplot as plt
        c_gif = uw.function.evaluate(c_soln.sym[0], xy_gif).reshape(ny_gif, nx_gif)
        fig, ax = plt.subplots(figsize=(8, 4), dpi=80)
        ax.contourf(xx_gif, yy_gif, c_gif, levels=50, cmap="Blues", vmin=0, vmax=1)
        cs = ax.contour(xx_gif, yy_gif, c_gif, levels=[0.1, 0.50, 0.9],
                   colors=["green", "orange", "red"], linewidths=1.5)
        ax.clabel(cs, fmt={0.10: "C=0.10", 0.50: "C=0.50", 0.90: "C=0.90"}, fontsize=9)

        ax.set_title(f"C  t*={tot_time:.3f}  step={i}")
        ax.set_aspect("equal")
        ax.set_xlabel("x (nd)"); ax.set_ylabel("y (nd)")
        frame_path = f"{outdir}/gif_frame_{i:04d}.png"
        plt.savefig(frame_path, dpi=80, bbox_inches="tight")
        plt.close(fig)
        gif_frames.append(frame_path)

    # if i % save_every == 0:
    #     h_soln.write_timestep(outfile, "H", index=i, outputPath=outdir)
    #     q_soln.write_timestep(outfile, "Q", index=i, outputPath=outdir)
    #     c_soln.write_timestep(outfile, "C", index=i, outputPath=outdir)


# %%
if make_gif and uw.mpi.rank == 0 and len(gif_frames) > 0:
    from PIL import Image
    imgs = [Image.open(f) for f in gif_frames]
    gif_path = f"{outdir}/henry_concentration.gif"
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(f"GIF saved to {gif_path}")

# %%
# with meshbox.access():
#     print(q_soln.data[:, 0].min(), q_soln.data[:, 0].max())

# %%
if uw.mpi.size == 1:
    
    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pvmesh.point_data["H"] = vis.scalar_fn_to_pv_points(pvmesh, h_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)
    
    velocity_points = vis.meshVariable_to_pv_cloud(q_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, q_soln.sym)
    
    # point sources at cell centres
    skip = 1
    points = np.zeros((meshbox._centroids[::skip].shape[0], 3))
    points[:, 0] = meshbox._centroids[::skip, 0]
    points[:, 1] = meshbox._centroids[::skip, 1]
    points[:, 2] = meshbox._centroids[::skip, 1]
    point_cloud = pv.PolyData(points)

    # pvstream = pvmesh.streamlines_from_source(
    #     point_cloud,
    #     vectors="V",
    #     integration_direction="both",
    #     max_time = 2,
    #     initial_step_length = 0.1, 
    #     max_step_length = 1
    # )

    pl = pv.Plotter(window_size=(750, 750))

    scalar_actor = pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="C",
                show_edges=True, use_transparency=False, opacity=1)

    vec_actor = pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=1, opacity=1)

    pl.show(cpos="xy")

# %%
# Benchmark validation: concentration isoclines vs. Henry (1964) semi-analytical solution
# Reference toe/top positions (in dimensional metres) from Segol (1975) Table 1,
# for the standard Henry parameters (a=0.263, b=0.1):
#   C=0.25 isocline: toe x≈0.52 m, top x≈1.43 m
#   C=0.50 isocline: toe x≈0.74 m, top x≈1.70 m
#   C=0.75 isocline: toe x≈1.00 m, top x≈1.90 m
# (non-dim: divide by height_dim = 1 m, so same values in nd coordinates)

if uw.mpi.size == 1:
    import matplotlib.pyplot as plt

    # Sample concentration on a fine grid
    nx, ny = 200, 100
    x_eval = np.linspace(minX, maxX, nx)
    y_eval = np.linspace(minY, maxY, ny)
    xx, yy = np.meshgrid(x_eval, y_eval)
    xy_pts = np.column_stack([xx.ravel(), yy.ravel()])
    c_vals = uw.function.evaluate(c_soln.sym[0], xy_pts).reshape(ny, nx)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)

    cf = ax.contourf(xx, yy, c_vals, levels=50, cmap="Blues")
    plt.colorbar(cf, ax=ax, label="Concentration C")

    # Numerical isoclines
    levels = [0.10, 0.50, 0.90]
    cs = ax.contour(xx, yy, c_vals, levels=levels, colors=["green", "orange", "red"], linewidths=2)
    ax.clabel(cs, fmt={0.10: "C=0.10", 0.50: "C=0.50", 0.90: "C=0.90"}, fontsize=9)

    # Reference positions from Segol (1975) — vertical lines at toe (y=0) for each isocline
    # ref_toe  = {0.25: 0.52, 0.50: 0.74, 0.75: 1.00}
    # ref_top  = {0.25: 1.43, 0.50: 1.70, 0.75: 1.90}
    # colors   = {0.25: "green", 0.50: "orange", 0.75: "red"}
    # for lv in levels:
    #     ax.plot(ref_toe[lv] / x0, 0,           marker="v", color=colors[lv], ms=8, label=f"Segol toe C={lv}")
    #     ax.plot(ref_top[lv] / x0, height_nd,   marker="^", color=colors[lv], ms=8, label=f"Segol top C={lv}")

    ax.set_xlabel("x (non-dim)")
    ax.set_ylabel("y (non-dim)")
    ax.set_title(f"Henry problem — concentration at t* = {tot_time:.3f} (step {maxsteps})")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{outdir}/henry_isoclines_step{maxsteps}.png", dpi=150)
    plt.show()

# %%
