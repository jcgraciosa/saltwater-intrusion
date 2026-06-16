# %%
# ### Henry problem — non-dimensionalisation via uw3 scaling module
#
# Scaling choice: [length] = H, [time] = H/K_eff
#   → K_eff_nd = 1,  D_nd = 1/Pe,  V_fn = q/φ  (no explicit Pe factor)
#   → t* is in units of H/K_eff ≈ 100 s  (multiply by K_eff/H to get dimensional time)
#
# Compare with Henry-problem-manual-nondim.py which used t0 = H²/D_mol.

# %%
import underworld3 as uw
import sympy
import numpy as np
import math
import os

# %%
res      = 32

Cdeg  = 3
Hdeg  = 2
Qdeg  = 2
order = 1
tol   = 1e-6

Hcont    = True
maxsteps = 150
make_gif = True
gif_every = 5

# %%
# Dimensional parameters (SI units)
width_dim      = 3.0         # m        domain width (Segol 1975 uses 3 m)
height_dim     = 1.0         # m        domain height
flow_rate_dim  = 6.6e-5      # m²/s     freshwater inflow (Henry 1964 original)
perm_dim       = 1.0204e-9   # m²       intrinsic permeability
porosity_dim   = 0.35        # —
fresh_dens_dim = 1000.       # kg/m³
salt_dens_dim  = 1025.       # kg/m³
grav_dim       = 9.81        # m/s²
dyn_visc_dim   = 1e-3        # Pa·s
mol_diff_dim   = 18.86e-6    # m²/s     molecular diffusion coefficient

u = uw.scaling.units

# %%
Ctarg   = 5.

outdir = (f"./output/Henry_nondim_res{res}_Cdeg{Cdeg}_Hdeg{Hdeg}"
          f"_Vdeg{Qdeg}_order{order}_Ctarg{Ctarg}")

if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok=True)

# %%
# -----------------------------------------------------------------------
# uw3 scaling setup
# Reference scales:  [length] = H,  [time] = H/K_eff,  [mass] = ρ_f H³
# This makes K_eff_nd = 1 and D_nd = 1/Pe (all bookkeeping done by module)
# -----------------------------------------------------------------------
K_eff_dim = fresh_dens_dim * grav_dim * perm_dim / dyn_visc_dim   # hydraulic conductivity [m/s]

ndscale = uw.scaling.get_coefficients()
ndscale["[length]"] = height_dim * u.meter
ndscale["[time]"]   = (height_dim / K_eff_dim) * u.second
ndscale["[mass]"]   = fresh_dens_dim * height_dim**3 * u.kilogram

print("SCALING COEFFICIENTS:")
print(f"  K_eff_dim = {K_eff_dim:.6e} m/s")
print(f"  [length]  = {ndscale['[length]']}")
print(f"  [time]    = {ndscale['[time]']}")
print(f"  [mass]    = {ndscale['[mass]']}")

# %%
# Non-dimensional quantities (computed by the scaling module, not by hand)
width_nd  = uw.scaling.non_dimensionalise(width_dim * u.meter)
height_nd = uw.scaling.non_dimensionalise(height_dim * u.meter)
K_eff_nd  = uw.scaling.non_dimensionalise(K_eff_dim * u.meter / u.second)
D_nd      = uw.scaling.non_dimensionalise(mol_diff_dim * u.meter**2 / u.second)
q_left_nd = uw.scaling.non_dimensionalise((flow_rate_dim / height_dim) * u.meter / u.second)

print("\nNON-DIMENSIONAL VALUES:")
print(f"  width_nd   = {width_nd:.4f}   (expected {width_dim/height_dim:.1f})")
print(f"  height_nd  = {height_nd:.4f}   (expected 1.0)")
print(f"  K_eff_nd   = {K_eff_nd:.6f}   (expected 1.0)")
print(f"  D_nd       = {D_nd:.6e}   (= 1/Pe,  Pe = {1./D_nd:.1f})")
print(f"  q_left_nd  = {q_left_nd:.6f}   (freshwater inflow flux)")

# %%
minX, maxX = 0., width_nd
minY, maxY = 0., height_nd

meshbox = uw.meshing.UnstructuredSimplexBox(
    minCoords=(minX, minY),
    maxCoords=(maxX, maxY),
    cellSize=1./res,
    regular=False,
    qdegree=3
)

# %%
if uw.mpi.size == 1 and uw.is_notebook:
    import pyvista as pv
    import underworld3.visualisation as vis
    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pl = pv.Plotter(window_size=(1000, 750))
    pl.add_mesh(pvmesh, edge_color="Black", show_edges=True, show_scalar_bar=False)
    pl.show()

# %%
meshbox.view()

# %%
# Mesh variables
q_soln = uw.discretisation.MeshVariable("Q", meshbox, meshbox.dim, degree=Qdeg)
h_soln = uw.discretisation.MeshVariable("H", meshbox, 1, degree=Hdeg, continuous=Hcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree=Cdeg)

# %%
# Density as a function of concentration (dimensional, enters only as a dimensionless ratio)
rho_expr  = fresh_dens_dim + (salt_dens_dim - fresh_dens_dim) * c_soln.sym[0]
grav_term = (rho_expr - fresh_dens_dim) / fresh_dens_dim   # dimensionless buoyancy ratio

# %%
# ---------------------------------------------------------
# Darcy flow solver  (steady-state, variable-density)
# PDE:  -∇·(K_eff_nd (∇h - s)) = 0
# ---------------------------------------------------------
darcy_solver = uw.systems.SteadyStateDarcy(
    mesh=meshbox, h_Field=h_soln, v_Field=q_soln, verbose=True
)
darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

x, y = meshbox.N.x, meshbox.N.y

darcy_solver.constitutive_model.Parameters.permeability = K_eff_nd            # = 1.0 by construction
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T
darcy_solver.tolerance = tol

# Left:   freshwater inflow (Neumann — Henry 1964 formulation)
darcy_solver.add_natural_bc(q_left_nd, "Left")

# Right:  hydrostatic seawater head (Dirichlet, varies with y)
h_right_nd = (salt_dens_dim / fresh_dens_dim) * (height_nd - y) + y
darcy_solver.add_dirichlet_bc([h_right_nd], "Right")

# Top / Bottom: no flow
darcy_solver.add_natural_bc(0., "Top")
darcy_solver.add_natural_bc(0., "Bottom")

darcy_solver._v_projector.smoothing = 0.
darcy_solver.petsc_options.setValue("snes_monitor", None)

print("\nDarcy constitutive model:")
print("  permeability:", darcy_solver.constitutive_model.Parameters.permeability.sym)
print("  s           :", darcy_solver.constitutive_model.Parameters.s.sym)

# %%
# ---------------------------------------------------------
# Advection-diffusion solver for concentration
# PDE:  ∂C/∂t + (q/φ)·∇C = D_nd ∇²C
#
# V_fn = q_soln/φ  (pore velocity, no explicit Pe factor)
# D_nd = 1/Pe      (from scaling module)
# ---------------------------------------------------------
adv_diff_solver = uw.systems.AdvDiffusionSLCN(
    mesh=meshbox,
    u_Field=c_soln,
    V_fn=q_soln.sym / porosity_dim,
    order=order,
    monotone_mode="clamp",
    verbose=True
)
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel
adv_diff_solver.constitutive_model.Parameters.diffusivity = D_nd   # = 1/Pe
adv_diff_solver.tolerance = tol

adv_diff_solver.add_dirichlet_bc(0., "Left")
adv_diff_solver.add_dirichlet_bc(1., "Right")

print("\nAdvDiff constitutive model:")
print("  diffusivity:", adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
# Initial dt estimate (semi-Lagrangian is unconditionally stable; advection CFL used for accuracy)
v_max_nd = float(q_left_nd) / porosity_dim   # pore velocity at inflow boundary
dt_diff  = meshbox.get_min_radius()**2 / D_nd  # diffusive limit (very relaxed: ~ Pe * dx²)
dt_adv   = Ctarg * meshbox.get_min_radius() / v_max_nd

print(f"\nInitial dt estimates:")
print(f"  V_fn at left BC:    {v_max_nd:.6f}")
print(f"  D_nd (= 1/Pe):      {D_nd:.6e}")
print(f"  Diffusion dt limit: {dt_diff:.4e}")
print(f"  Advection dt:       {dt_adv:.4e}")

dt_use = dt_adv

# %%
def v_rms(mesh=meshbox, v_solution=q_soln):
    return math.sqrt(uw.maths.Integral(meshbox, v_solution.fn.dot(v_solution.fn)).evaluate())


def compute_dt(q_soln, min_radius, Ctarg):
    """CFL-based dt using 99th-percentile Darcy velocity (avoids corner spikes).
    Transport velocity = q/φ, so CFL gives dt = Ctarg * dx * φ / v_rep."""
    from mpi4py import MPI
    v_mag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    v_rep_local = float(np.percentile(v_mag, 99)) if len(v_mag) > 0 else 0.0
    v_rep = MPI.COMM_WORLD.allreduce(v_rep_local, op=MPI.MAX)
    if v_rep == 0.0:
        return dt_adv
    return Ctarg * min_radius * porosity_dim / v_rep

# %%
# Initial solves
darcy_solver.solve()
dt_use = compute_dt(q_soln, meshbox.get_min_radius(), Ctarg)
adv_diff_solver.solve(timestep=dt_use, zero_init_guess=False, verbose=False)

# %%
tot_time   = 0.
gif_frames = []

nx_gif, ny_gif = 200, 100
x_gif = np.linspace(minX, maxX, nx_gif)
y_gif = np.linspace(minY, maxY, ny_gif)
xx_gif, yy_gif = np.meshgrid(x_gif, y_gif)
xy_gif = np.column_stack([xx_gif.ravel(), yy_gif.ravel()])

# %%
for i in range(maxsteps):

    adv_diff_solver.solve(timestep=dt_use, zero_init_guess=True, verbose=False)
    darcy_solver.solve(verbose=False)

    vrms = v_rms()
    tot_time += dt_use
    v_mag_diag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    dt_use = compute_dt(q_soln, meshbox.get_min_radius(), Ctarg)

    t_dim = uw.scaling.dimensionalise(tot_time, u.second)

    if uw.mpi.rank == 0:
        print(f"Step {i:4d}; vrms {vrms:.4e}; v99 {np.percentile(v_mag_diag,99):.4e};"
              f" vmax {v_mag_diag.max():.4e}; dt {dt_use:.2e};"
              f" t* {tot_time:.3f} [{t_dim.magnitude:.0f} s]")

    if make_gif and uw.mpi.rank == 0 and (i % gif_every == 0 or i == maxsteps - 1):
        import matplotlib.pyplot as plt
        c_gif = uw.function.evaluate(c_soln.sym[0], xy_gif).reshape(ny_gif, nx_gif)
        fig, ax = plt.subplots(figsize=(8, 4), dpi=80)
        ax.contourf(xx_gif, yy_gif, c_gif, levels=50, cmap="Blues", vmin=0, vmax=1)
        cs = ax.contour(xx_gif, yy_gif, c_gif, levels=[0.1, 0.50, 0.9],
                        colors=["green", "orange", "red"], linewidths=1.5)
        ax.clabel(cs, fmt={0.10: "C=0.10", 0.50: "C=0.50", 0.90: "C=0.90"}, fontsize=9)
        ax.set_title(f"C  t*={tot_time:.2f}  [{t_dim.magnitude:.0f} s]  step={i}")
        ax.set_aspect("equal")
        ax.set_xlabel("x (nd)"); ax.set_ylabel("y (nd)")
        frame_path = f"{outdir}/gif_frame_{i:04d}.png"
        plt.savefig(frame_path, dpi=80, bbox_inches="tight")
        plt.close(fig)
        gif_frames.append(frame_path)

# %%
if make_gif and uw.mpi.rank == 0 and len(gif_frames) > 0:
    from PIL import Image
    imgs = [Image.open(f) for f in gif_frames]
    gif_path = f"{outdir}/henry_concentration.gif"
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(f"GIF saved to {gif_path}")

# %%
if uw.mpi.size == 1:
    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pvmesh.point_data["H"] = vis.scalar_fn_to_pv_points(pvmesh, h_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)

    velocity_points = vis.meshVariable_to_pv_cloud(q_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, q_soln.sym)

    pl = pv.Plotter(window_size=(750, 750))
    pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="C",
                show_edges=True, use_transparency=False, opacity=1)
    pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=1, opacity=1)
    pl.show(cpos="xy")

# %%
# Benchmark validation: concentration isoclines vs. Segol (1975)
# Reference toe/top positions (Segol 1975 Table 1, a=0.263, b=0.1):
#   C=0.25: toe x≈0.52 m, top x≈1.43 m
#   C=0.50: toe x≈0.74 m, top x≈1.70 m
#   C=0.75: toe x≈1.00 m, top x≈1.90 m
# (non-dim: same values since height_dim = 1 m)
if uw.mpi.size == 1:
    import matplotlib.pyplot as plt

    nx, ny = 200, 100
    x_eval = np.linspace(minX, maxX, nx)
    y_eval = np.linspace(minY, maxY, ny)
    xx, yy = np.meshgrid(x_eval, y_eval)
    xy_pts = np.column_stack([xx.ravel(), yy.ravel()])
    c_vals = uw.function.evaluate(c_soln.sym[0], xy_pts).reshape(ny, nx)

    t_dim_final = uw.scaling.dimensionalise(tot_time, u.second)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
    cf = ax.contourf(xx, yy, c_vals, levels=50, cmap="Blues")
    plt.colorbar(cf, ax=ax, label="Concentration C")

    levels = [0.10, 0.50, 0.90]
    cs = ax.contour(xx, yy, c_vals, levels=levels, colors=["green", "orange", "red"], linewidths=2)
    ax.clabel(cs, fmt={0.10: "C=0.10", 0.50: "C=0.50", 0.90: "C=0.90"}, fontsize=9)

    ax.set_xlabel("x (non-dim)")
    ax.set_ylabel("y (non-dim)")
    ax.set_title(f"Henry problem — C at t*={tot_time:.2f}  [{t_dim_final.magnitude:.0f} s]  (step {maxsteps})")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(f"{outdir}/henry_isoclines_step{maxsteps}.png", dpi=150)
    plt.show()

# %%
if uw.mpi.size == 1:
    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pvmesh.point_data["H"] = vis.scalar_fn_to_pv_points(pvmesh, h_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)

    velocity_points = vis.meshVariable_to_pv_cloud(q_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, q_soln.sym)

    pl = pv.Plotter(window_size=(750, 750))
    pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="H",
                show_edges=True, use_transparency=False, opacity=1)
    pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=5, opacity=1)
    pl.show(cpos="xy")
# %%
