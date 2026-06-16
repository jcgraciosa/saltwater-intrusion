# %%
# ### Elder problem — non-dimensionalisation via uw3 scaling module
#
# Standard variable-density benchmark (Elder 1967, solute analogue).
# Dense brine source at top-centre; purely buoyancy-driven convection.
#
# Scaling: [length] = H, [time] = H²/D  (diffusion time scale)
#   → D_nd = 1.0,  K_eff_nd ≈ Ra/α  (Rayleigh-Darcy number / solutal expansion)
#   → t* in units of H²/D ≈ 6.3e9 s ≈ 200 yr

# %%
import underworld3 as uw
import sympy
import numpy as np
import math
import os

# %%
res   = 32

Cdeg  = 3
Pdeg  = 1
Vdeg  = 2
order = 1
tol   = 1e-6

Pcont    = True
maxsteps = 25000   # safety cap — loop stops early at t*=1.0
make_gif = True
gif_every = 10    # ~50 GIF frames for t*=0→1
Ctarg    = 1.

# %%
# Dimensional parameters (SI)
width_dim      = 600.        # m      (W = 4H)
height_dim     = 150.        # m
mol_diff_dim   = 3.565e-6    # m²/s   molecular diffusion coefficient
perm_dim       = 4.845e-13   # m²     Ra ≈ 400 (Kolditz et al. 1998)
porosity_dim   = 0.1
fresh_dens_dim = 1000.       # kg/m³
salt_dens_dim  = 1200.       # kg/m³
grav_dim       = 9.81        # m/s²
dyn_visc_dim   = 1e-3        # Pa·s  (Kolditz et al. 1998 standard; gives Ra=400 exactly)

alpha_dim = (salt_dens_dim - fresh_dens_dim) / fresh_dens_dim   # = 0.2 (solutal expansion)

u = uw.scaling.units

# %%
outdir = (f"./output/Elder_res{res}_Cdeg{Cdeg}_Pdeg{Pdeg}"
          f"_Vdeg{Vdeg}_order{order}_Ctarg{Ctarg}")
if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok=True)

# %%
# -----------------------------------------------------------------------
# uw3 scaling setup
# [length] = H = 150 m
# [time]   = H²/D  (diffusion time ≈ 200 yr) → D_nd = 1.0
# [mass]   = ρ_f H³
# K_eff_nd = K_eff·H/D  (≈ Ra/α, the Rayleigh-Darcy permeability)
# -----------------------------------------------------------------------
K_eff_dim = perm_dim * fresh_dens_dim * grav_dim / dyn_visc_dim   # hydraulic conductivity [m/s]

ndscale = uw.scaling.get_coefficients()
ndscale["[length]"] = height_dim * u.meter
ndscale["[time]"]   = (height_dim**2 / mol_diff_dim) * u.second
ndscale["[mass]"]   = fresh_dens_dim * height_dim**3 * u.kilogram

print("SCALING COEFFICIENTS:")
print(f"  K_eff_dim = {K_eff_dim:.4e} m/s")
print(f"  [length]  = {ndscale['[length]']}")
print(f"  [time]    = {ndscale['[time]']}")
print(f"  [mass]    = {ndscale['[mass]']}")

# %%
width_nd  = uw.scaling.non_dimensionalise(width_dim  * u.meter)
height_nd = uw.scaling.non_dimensionalise(height_dim * u.meter)
K_eff_nd  = uw.scaling.non_dimensionalise(K_eff_dim  * u.meter / u.second)
D_nd      = uw.scaling.non_dimensionalise(mol_diff_dim * u.meter**2 / u.second)

Ra = K_eff_nd * alpha_dim / porosity_dim   # Rayleigh-Darcy number: K_eff·H·Δρ/(ρ_f·φ·D)

print("\nNON-DIMENSIONAL VALUES:")
print(f"  width_nd   = {width_nd:.4f}   (expected {width_dim/height_dim:.1f})")
print(f"  height_nd  = {height_nd:.4f}   (expected 1.0)")
print(f"  K_eff_nd   = {K_eff_nd:.4f}   (K_eff·H/D)")
print(f"  D_nd       = {D_nd:.6f}   (expected 1.0)")
print(f"  Ra         = {Ra:.1f}    (K_eff_nd · α / φ, should be ~400)")

# %%
minX, maxX = 0., width_nd
minY, maxY = 0., height_nd

meshbox = uw.meshing.UnstructuredSimplexBox(
    minCoords=(minX, minY),
    maxCoords=(maxX, maxY),
    cellSize=1. / res,
    regular=False,
    qdegree=3
)

# %%
if uw.mpi.size == 1 and uw.is_notebook:
    import pyvista as pv
    import underworld3.visualisation as vis
    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pl = pv.Plotter(window_size=(1200, 400))
    pl.add_mesh(pvmesh, edge_color="Black", show_edges=True, show_scalar_bar=False)
    pl.show()

# %%
meshbox.view()

# %%
# Mesh variables
v_soln = uw.discretisation.MeshVariable("V", meshbox, meshbox.dim, degree=Vdeg)
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree=Pdeg, continuous=Pcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree=Cdeg)

# %%
# Buoyancy term (dimensionless density ratio): grav_term = (ρ−ρ_f)/ρ_f = α·C
grav_term = alpha_dim * c_soln.sym[0]

# %%
# ---------------------------------------------------------
# Darcy flow solver  (steady-state, variable-density)
# PDE:  -∇·(K_eff_nd (∇h − s)) = 0
# Dense fluid (C>0) has grav_term>0 → s_y = -grav_term < 0 → sinks ✓
# ---------------------------------------------------------
darcy_solver = uw.systems.SteadyStateDarcy(
    mesh=meshbox, h_Field=p_soln, v_Field=v_soln, verbose=True
)
darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

darcy_solver.constitutive_model.Parameters.permeability = K_eff_nd
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T
darcy_solver.tolerance = tol

x, y = meshbox.N.x, meshbox.N.y

# Top:   constant head h=0 (free surface — allows inflow/outflow)
darcy_solver.add_dirichlet_bc(0.0, "Top")
# Bottom / Left / Right: no-flow (Neumann = 0)
darcy_solver.add_natural_bc(0., "Bottom")
darcy_solver.add_natural_bc(0., "Left")
darcy_solver.add_natural_bc(0., "Right")

darcy_solver._v_projector.smoothing = 0.
darcy_solver.petsc_options.setValue("snes_monitor", None)

print("\nDarcy constitutive model:")
print("  permeability:", darcy_solver.constitutive_model.Parameters.permeability.sym)
print("  s           :", darcy_solver.constitutive_model.Parameters.s.sym)

# %%
# ---------------------------------------------------------
# Advection-diffusion solver for concentration
# PDE:  ∂C/∂t + (v/φ)·∇C = D_nd ∇²C
# D_nd = 1.0  (with H²/D time scale)
# V_fn = v/φ  (pore velocity — no explicit Ra factor)
# ---------------------------------------------------------
adv_diff_solver = uw.systems.AdvDiffusionSLCN(
    mesh=meshbox,
    u_Field=c_soln,
    V_fn=v_soln.sym / porosity_dim,
    order=order,
    monotone_mode="clamp",
    verbose=True
)
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel
adv_diff_solver.constitutive_model.Parameters.diffusivity = D_nd   # = 1.0
adv_diff_solver.tolerance = tol

# Dense brine at top-centre (middle 50% of width), freshwater at top corners and bottom
x, y = meshbox.N.x, meshbox.N.y
c_top_expr = sympy.Piecewise(
    (1.0, (x >= 0.25 * width_nd) & (x <= 0.75 * width_nd)),
    (0., True)
)
adv_diff_solver.add_dirichlet_bc(sympy.Matrix([c_top_expr]), "Top")
adv_diff_solver.add_dirichlet_bc(0., "Bottom")
# Left / Right: no-flux (natural BC, default)

print("\nAdvDiff constitutive model:")
print("  diffusivity:", adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
def v_rms():
    return math.sqrt(uw.maths.Integral(meshbox, v_soln.fn.dot(v_soln.fn)).evaluate())


def compute_dt(v_soln, min_radius, Ctarg):
    """CFL-based dt: transport velocity = v/φ, so dt = Ctarg·dx·φ/v_rep.
    Falls back to diffusive dt (dx²/D_nd) when flow is zero (start-up)."""
    from mpi4py import MPI
    v_mag = np.sqrt(v_soln.data[:, 0]**2 + v_soln.data[:, 1]**2)
    v_rep_local = float(np.percentile(v_mag, 99)) if len(v_mag) > 0 else 0.0
    v_rep = MPI.COMM_WORLD.allreduce(v_rep_local, op=MPI.MAX)
    if v_rep == 0.0:
        return min_radius**2 / D_nd   # diffusive stability fallback
    return Ctarg * min_radius * porosity_dim / v_rep

# %%
# Initial solves (C=0 everywhere → no density gradient → no flow on first Darcy solve)
darcy_solver.solve()
dt_use = compute_dt(v_soln, meshbox.get_min_radius(), Ctarg)
adv_diff_solver.solve(timestep=dt_use, zero_init_guess=False, verbose=False)

print(f"\nInitial dt: {dt_use:.4e}  (t_dim = {uw.scaling.dimensionalise(dt_use, u.second).to('year').magnitude:.2f} yr)")

# %%
tot_time   = 0.
gif_frames = []

nx_gif, ny_gif = 300, 80
x_gif = np.linspace(minX, maxX, nx_gif)
y_gif = np.linspace(minY, maxY, ny_gif)
xx_gif, yy_gif = np.meshgrid(x_gif, y_gif)
xy_gif = np.column_stack([xx_gif.ravel(), yy_gif.ravel()])

# %%
# Kolditz et al. (1998) benchmark snapshot times
t_star_snaps = [0.1, 0.2, 0.4, 0.6, 1.0]
snaps_saved  = set()

for i in range(maxsteps):
    if tot_time >= 1.0:
        break

    adv_diff_solver.solve(timestep=dt_use, zero_init_guess=True, verbose=False)
    darcy_solver.solve(verbose=False)

    vrms = v_rms()
    tot_time += dt_use
    v_mag_diag = np.sqrt(v_soln.data[:, 0]**2 + v_soln.data[:, 1]**2)
    dt_use = compute_dt(v_soln, meshbox.get_min_radius(), Ctarg)

    t_yr = uw.scaling.dimensionalise(tot_time, u.second).to("year").magnitude

    if uw.mpi.rank == 0:
        print(f"Step {i:4d}; vrms {vrms:.4e}; v99 {np.percentile(v_mag_diag,99):.4e};"
              f" vmax {v_mag_diag.max():.4e}; dt {dt_use:.2e};"
              f" t* {tot_time:.5f}  [{t_yr:.2f} yr]")

    # Save benchmark snapshots the first time each target t* is crossed
    if uw.mpi.rank == 0:
        import matplotlib.pyplot as plt
        for t_snap in t_star_snaps:
            if t_snap not in snaps_saved and tot_time >= t_snap:
                c_snap = uw.function.evaluate(c_soln.sym[0], xy_gif).reshape(ny_gif, nx_gif)
                fig, ax = plt.subplots(figsize=(12, 3), dpi=120)
                ax.contourf(xx_gif, yy_gif, c_snap, levels=50, cmap="Blues", vmin=0, vmax=1)
                cs = ax.contour(xx_gif, yy_gif, c_snap, levels=[0.2, 0.6],
                                colors=["orange", "red"], linewidths=2)
                ax.clabel(cs, fmt={0.2: "C=0.2", 0.6: "C=0.6"}, fontsize=10)
                ax.set_title(f"Elder  t*={tot_time:.3f} [{t_yr:.0f} yr]  (benchmark ref t*={t_snap})")
                ax.set_aspect("equal")
                ax.set_xlabel("x (nd)"); ax.set_ylabel("y (nd)")
                snap_path = f"{outdir}/snapshot_tstar{t_snap}.png"
                plt.savefig(snap_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"  Snapshot saved: {snap_path}")
                snaps_saved.add(t_snap)

    if make_gif and uw.mpi.rank == 0 and (i % gif_every == 0 or tot_time >= 1.0):
        import matplotlib.pyplot as plt
        c_gif = uw.function.evaluate(c_soln.sym[0], xy_gif).reshape(ny_gif, nx_gif)
        fig, ax = plt.subplots(figsize=(10, 3), dpi=80)
        ax.contourf(xx_gif, yy_gif, c_gif, levels=50, cmap="Blues", vmin=0, vmax=1)
        cs = ax.contour(xx_gif, yy_gif, c_gif, levels=[0.2, 0.6],
                        colors=["orange", "red"], linewidths=1.5)
        ax.clabel(cs, fmt={0.2: "C=0.2", 0.6: "C=0.6"}, fontsize=9)
        ax.set_title(f"C  t*={tot_time:.5f}  [{t_yr:.1f} yr]  step={i}")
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
    gif_path = f"{outdir}/elder_concentration.gif"
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=100, loop=0)
    print(f"GIF saved to {gif_path}")

# %%
if uw.mpi.size == 1:
    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pvmesh.point_data["P"] = vis.scalar_fn_to_pv_points(pvmesh, p_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)

    velocity_points = vis.meshVariable_to_pv_cloud(v_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, v_soln.sym)

    pl = pv.Plotter(window_size=(1200, 400))
    pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="C",
                show_edges=False, use_transparency=False, opacity=1)
    pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=0.01, opacity=1)
    pl.show(cpos="xy")

# %%
# Benchmark validation: concentration isoclines
# Elder (1967) / Kolditz et al. (1998) reference: at t* ≈ 0.1 (≈ 20 yr),
# C=0.2 isocline shows 3 downwelling fingers; C=0.6 tracks the central plume.
if uw.mpi.size == 1:
    import matplotlib.pyplot as plt

    nx, ny = 300, 80
    x_eval = np.linspace(minX, maxX, nx)
    y_eval = np.linspace(minY, maxY, ny)
    xx, yy = np.meshgrid(x_eval, y_eval)
    xy_pts = np.column_stack([xx.ravel(), yy.ravel()])
    c_vals = uw.function.evaluate(c_soln.sym[0], xy_pts).reshape(ny, nx)

    t_yr_final = uw.scaling.dimensionalise(tot_time, u.second).to("year").magnitude

    fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
    cf = ax.contourf(xx, yy, c_vals, levels=50, cmap="Blues")
    plt.colorbar(cf, ax=ax, label="Concentration C")
    cs = ax.contour(xx, yy, c_vals, levels=[0.2, 0.6],
                    colors=["orange", "red"], linewidths=2)
    ax.clabel(cs, fmt={0.2: "C=0.2", 0.6: "C=0.6"}, fontsize=9)
    ax.set_xlabel("x (non-dim)")
    ax.set_ylabel("y (non-dim)")
    ax.set_title(f"Elder problem — C at t*={tot_time:.5f}  [{t_yr_final:.1f} yr]  (step {maxsteps})")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(f"{outdir}/elder_isoclines_step{maxsteps}.png", dpi=150)
    plt.show()

# %%
