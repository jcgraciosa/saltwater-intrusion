# %%
# ### Rectangular island freshwater lens — Ghyben-Herzberg benchmark
#
# Phase 1: rectangular aquifer, freshwater recharge at top, seawater on left/right.
# Impermeable base. Variable-density Darcy + solute transport.
#
# Scaling: [length] = H, [time] = H/K_eff  (same as Henry-problem-nondim.py)
#   → K_eff_nd = 1,  D_nd = 1/Pe
#
# Validation: Ghyben-Herzberg relation
#   z_i = (ρ_f / Δρ) * h_f = 40 * h_f

# %%
import underworld3 as uw
import sympy
import numpy as np
import math
import os

# %%
res      = 16

Cdeg  = 3
Hdeg  = 2
Qdeg  = 2
order = 1
tol   = 1e-6

Hcont    = True
maxsteps = 2000
make_gif = True
gif_every = 5
Ctarg    = 5.

# %%
# Dimensional parameters (SI)
width_dim      = 1000.       # m    full island width (half-width L = 500 m)
height_dim     = 100.        # m    aquifer depth below sea level
recharge_dim   = 1.0e-8      # m/s  freshwater recharge (~158 mm/yr)
perm_dim       = 1.0204e-11  # m²   intrinsic permeability
porosity_dim   = 0.3         # —
fresh_dens_dim = 1000.       # kg/m³
salt_dens_dim  = 1025.       # kg/m³
grav_dim       = 9.81        # m/s²
dyn_visc_dim   = 1e-3        # Pa·s
mol_diff_dim   = 1e-9        # m²/s  molecular diffusion of NaCl in water (Pe_recharge >> 1)

u = uw.scaling.units

# %%
outdir = (f"./output/Island_res{res}_Cdeg{Cdeg}_Hdeg{Hdeg}"
          f"_Vdeg{Qdeg}_order{order}_Ctarg{Ctarg}")

if uw.mpi.rank == 0:
    os.makedirs(outdir, exist_ok=True)

# %%
# -----------------------------------------------------------------------
# uw3 scaling:  [length] = H,  [time] = H/K_eff,  [mass] = ρ_f H³
# -----------------------------------------------------------------------
K_eff_dim = perm_dim * fresh_dens_dim * grav_dim / dyn_visc_dim

ndscale = uw.scaling.get_coefficients()
ndscale["[length]"] = height_dim * u.meter
ndscale["[time]"]   = (height_dim / K_eff_dim) * u.second
ndscale["[mass]"]   = fresh_dens_dim * height_dim**3 * u.kilogram

print("SCALING:")
print(f"  K_eff_dim = {K_eff_dim:.4e} m/s")
print(f"  [length]  = {ndscale['[length]']}")
print(f"  [time]    = {ndscale['[time]']}")
print(f"  [mass]    = {ndscale['[mass]']}")

# %%
width_nd      = uw.scaling.non_dimensionalise(width_dim  * u.meter)
height_nd     = uw.scaling.non_dimensionalise(height_dim * u.meter)
K_eff_nd      = uw.scaling.non_dimensionalise(K_eff_dim  * u.meter / u.second)
D_nd          = uw.scaling.non_dimensionalise(mol_diff_dim * u.meter**2 / u.second)
q_recharge_nd = uw.scaling.non_dimensionalise(recharge_dim * u.meter / u.second)

alpha_dim    = (salt_dens_dim - fresh_dens_dim) / fresh_dens_dim  # = 0.025
Ghyben_ratio = fresh_dens_dim / (salt_dens_dim - fresh_dens_dim)  # = 40

print("\nNON-DIM VALUES:")
print(f"  width_nd      = {width_nd:.2f}   (expected {width_dim/height_dim:.1f})")
print(f"  height_nd     = {height_nd:.4f}   (expected 1.0)")
print(f"  K_eff_nd      = {K_eff_nd:.6f}   (expected 1.0)")
print(f"  D_nd          = {D_nd:.4e}   (= 1/Pe, Pe = {1/D_nd:.0f})")
print(f"  q_recharge_nd = {q_recharge_nd:.4e}   (recharge / K_eff)")
print(f"  Ghyben ratio  = {Ghyben_ratio:.0f}   (ρ_f / Δρ)")

# Dupuit-Ghyben-Herzberg analytical prediction at island centre
L_dim      = width_dim / 2.
h_f_centre = math.sqrt(recharge_dim * L_dim**2 / (K_eff_dim * (1. + Ghyben_ratio)))
z_i_centre = Ghyben_ratio * h_f_centre
print(f"\nGhyben-Herzberg (Dupuit, at centre):")
print(f"  h_f(0) = {h_f_centre:.2f} m above sea level")
print(f"  z_i(0) = {z_i_centre:.1f} m below sea level")
print(f"  {'contained in domain (OK)' if z_i_centre < height_dim else 'EXCEEDS domain depth — increase height_dim'}")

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
meshbox.view()

# %%
q_soln = uw.discretisation.MeshVariable("Q", meshbox, meshbox.dim, degree=Qdeg)
h_soln = uw.discretisation.MeshVariable("H", meshbox, 1, degree=Hdeg, continuous=Hcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree=Cdeg)

# Island starts as seawater-filled aquifer: C=1 gives hydrostatic equilibrium with h_sw_nd BCs
# (with C=0 initial condition, h_sw_nd creates spurious upward flow that prevents lens formation)
c_soln.data[...] = 1.0

# %%
rho_expr  = fresh_dens_dim + (salt_dens_dim - fresh_dens_dim) * c_soln.sym[0]
grav_term = (rho_expr - fresh_dens_dim) / fresh_dens_dim

# %%
# ---------------------------------------------------------
# Darcy solver
# ---------------------------------------------------------
darcy_solver = uw.systems.SteadyStateDarcy(
    mesh=meshbox, h_Field=h_soln, v_Field=q_soln, verbose=True
)
darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

x, y = meshbox.N.x, meshbox.N.y

darcy_solver.constitutive_model.Parameters.permeability = K_eff_nd
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T
darcy_solver.tolerance = tol

# Seawater hydrostatic head on both lateral boundaries (same formula as Henry right BC)
h_sw_nd = (salt_dens_dim / fresh_dens_dim) * (height_nd - y) + y
darcy_solver.add_dirichlet_bc([h_sw_nd], "Left")
darcy_solver.add_dirichlet_bc([h_sw_nd], "Right")

# Freshwater recharge at top: positive = inward flux (convention matches Henry left BC)
darcy_solver.add_natural_bc(q_recharge_nd, "Top")

# Impermeable base
darcy_solver.add_natural_bc(0., "Bottom")

darcy_solver._v_projector.smoothing = 0.
darcy_solver.petsc_options.setValue("snes_monitor", None)

print("\nDarcy constitutive model:")
print("  permeability:", darcy_solver.constitutive_model.Parameters.permeability.sym)
print("  s           :", darcy_solver.constitutive_model.Parameters.s.sym)

# %%
# ---------------------------------------------------------
# Advection-diffusion solver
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
adv_diff_solver.constitutive_model.Parameters.diffusivity = D_nd
adv_diff_solver.tolerance = tol

adv_diff_solver.add_dirichlet_bc(1., "Left")   # seawater
adv_diff_solver.add_dirichlet_bc(1., "Right")  # seawater
adv_diff_solver.add_dirichlet_bc(0., "Top")    # freshwater recharge
# Bottom: no-flux (natural BC, default)

print("\nAdvDiff constitutive model:")
print("  diffusivity:", adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
def v_rms():
    return math.sqrt(uw.maths.Integral(meshbox, q_soln.fn.dot(q_soln.fn)).evaluate())


def compute_dt(q_soln, min_radius, Ctarg):
    from mpi4py import MPI
    v_mag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    v_rep_local = float(np.percentile(v_mag, 99)) if len(v_mag) > 0 else 0.0
    v_rep = MPI.COMM_WORLD.allreduce(v_rep_local, op=MPI.MAX)
    if v_rep == 0.0:
        return Ctarg * min_radius * porosity_dim / (K_eff_nd * alpha_dim)
    return Ctarg * min_radius * porosity_dim / v_rep

# %%
darcy_solver.solve()
dt_use = compute_dt(q_soln, meshbox.get_min_radius(), Ctarg)
adv_diff_solver.solve(timestep=dt_use, zero_init_guess=False, verbose=False)

# %%
tot_time   = 0.
vrms_prev  = 0.
conv_tol   = 1e-6
gif_frames = []

nx_gif, ny_gif = 400, 50
x_gif = np.linspace(minX, maxX, nx_gif)
y_gif = np.linspace(minY, maxY, ny_gif)
xx_gif, yy_gif = np.meshgrid(x_gif, y_gif)
xy_gif = np.column_stack([xx_gif.ravel(), yy_gif.ravel()])

# Analytical Ghyben-Herzberg curve (time-independent, pre-computed once)
_x_local  = x_gif - width_nd / 2.
_h_f_sq   = np.maximum(0., q_recharge_nd / (K_eff_nd * (1. + Ghyben_ratio))
                        * ((width_nd / 2.)**2 - _x_local**2))
_z_i      = Ghyben_ratio * np.sqrt(_h_f_sq) * height_dim   # depth below sea level [m]
y_gh_gif  = height_dim - _z_i                               # y position in plot [m]

# %%
for i in range(maxsteps):

    adv_diff_solver.solve(timestep=dt_use, zero_init_guess=True, verbose=False)
    darcy_solver.solve(verbose=False)

    vrms      = v_rms()
    tot_time += dt_use
    v_mag_diag = np.sqrt(q_soln.data[:, 0]**2 + q_soln.data[:, 1]**2)
    dt_use    = compute_dt(q_soln, meshbox.get_min_radius(), Ctarg)

    t_yr = uw.scaling.dimensionalise(tot_time, u.second).magnitude / (365.25 * 24 * 3600)

    rel_change = abs(vrms - vrms_prev) / (vrms_prev + 1e-16)
    vrms_prev  = vrms

    if uw.mpi.rank == 0:
        print(f"Step {i:4d}; vrms {vrms:.4e}; rel_change {rel_change:.2e};"
              f" dt {dt_use:.2e}; t* {tot_time:.3f} [{t_yr:.1f} yr]")

    if rel_change < conv_tol and i > 10:
        if uw.mpi.rank == 0:
            print(f"Converged at step {i}: rel_change {rel_change:.2e} < {conv_tol}")
        break

    if make_gif and uw.mpi.rank == 0 and (i % gif_every == 0 or i == maxsteps - 1):
        import matplotlib.pyplot as plt
        c_gif = uw.function.evaluate(c_soln.sym[0], xy_gif).reshape(ny_gif, nx_gif)
        fig, ax = plt.subplots(figsize=(14, 2), dpi=80)
        ax.contourf(xx_gif * height_dim, yy_gif * height_dim, c_gif,
                    levels=50, cmap="Blues", vmin=0, vmax=1)
        cs = ax.contour(xx_gif * height_dim, yy_gif * height_dim, c_gif,
                        levels=[0.1, 0.5, 0.9], colors=["green", "orange", "red"], linewidths=1.5)
        ax.clabel(cs, fmt={0.1: "C=0.1", 0.5: "C=0.5", 0.9: "C=0.9"}, fontsize=8)
        ax.plot(x_gif * height_dim, y_gh_gif, 'r--', lw=1.5, label="G-H analytical")
        ax.legend(loc="lower center", fontsize=7)
        ax.set_title(f"Island lens  t*={tot_time:.3f}  [{t_yr:.0f} yr]  step={i}")
        ax.set_xlabel("x [m]"); ax.set_ylabel("depth [m]")
        frame_path = f"{outdir}/gif_frame_{i:04d}.png"
        plt.savefig(frame_path, dpi=80, bbox_inches="tight")
        plt.close(fig)
        gif_frames.append(frame_path)

# %%
if make_gif and uw.mpi.rank == 0 and len(gif_frames) > 0:
    from PIL import Image
    imgs = [Image.open(f) for f in gif_frames]
    gif_path = f"{outdir}/island_lens.gif"
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=150, loop=0)
    print(f"GIF saved to {gif_path}")

# %%
# -----------------------------------------------------------------------
# Validation: Ghyben-Herzberg
# -----------------------------------------------------------------------
if uw.mpi.size == 1:
    import matplotlib.pyplot as plt

    nx, ny = 400, 100
    x_eval = np.linspace(minX, maxX, nx)
    y_eval = np.linspace(minY, maxY, ny)
    xx, yy = np.meshgrid(x_eval, y_eval)
    xy_pts = np.column_stack([xx.ravel(), yy.ravel()])
    c_vals = uw.function.evaluate(c_soln.sym[0], xy_pts).reshape(ny, nx)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=100)

    # --- Concentration field ---
    ax = axes[0]
    cf = ax.contourf(xx * height_dim, yy * height_dim, c_vals, levels=50, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(cf, ax=ax, label="C")
    cs = ax.contour(xx * height_dim, yy * height_dim, c_vals, levels=[0.5],
                    colors=["orange"], linewidths=2)
    ax.clabel(cs, fmt={0.5: "C=0.5"}, fontsize=10)
    t_yr_final = uw.scaling.dimensionalise(tot_time, u.second).magnitude / (365.25 * 24 * 3600)
    ax.set_title(f"Island freshwater lens  t* = {tot_time:.3f}  [{t_yr_final:.0f} yr]")
    ax.set_xlabel("x [m]"); ax.set_ylabel("depth [m]")

    # --- Ghyben-Herzberg comparison ---
    ax2 = axes[1]

    # Numerical C=0.5 isocline depth below sea level at each x
    c05_depth = np.full(nx, np.nan)
    for ix in range(nx):
        col = c_vals[:, ix]
        crossings = np.where(np.diff(np.sign(col - 0.5)))[0]
        if len(crossings) > 0:
            j = crossings[-1]
            frac = (0.5 - col[j]) / (col[j+1] - col[j]) if col[j+1] != col[j] else 0.
            y_cross = y_eval[j] + frac * (y_eval[j+1] - y_eval[j])
            c05_depth[ix] = (height_nd - y_cross) * height_dim  # depth below sea [m]

    # Analytical: z_i(x) = Ghyben_ratio * h_f(x), Dupuit h_f profile
    x_centre_nd = width_nd / 2.
    L_nd        = width_nd / 2.
    x_local_nd  = x_eval - x_centre_nd
    h_f_sq_nd   = np.maximum(0., q_recharge_nd / (K_eff_nd * (1. + Ghyben_ratio))
                              * (L_nd**2 - x_local_nd**2))
    z_analytical = Ghyben_ratio * np.sqrt(h_f_sq_nd) * height_dim  # [m]

    ax2.plot(x_eval * height_dim, c05_depth, 'b-', lw=2, label="C=0.5 isocline (model)")
    ax2.plot(x_eval * height_dim, z_analytical, 'r--', lw=2, label="Ghyben-Herzberg + Dupuit (analytical)")
    ax2.invert_yaxis()
    ax2.set_xlabel("x [m]")
    ax2.set_ylabel("Interface depth below sea level [m]")
    ax2.legend()
    ax2.set_title("Ghyben-Herzberg validation")

    plt.tight_layout()
    plt.savefig(f"{outdir}/island_ghyben_step{maxsteps}.png", dpi=150)
    plt.show()

# %%
