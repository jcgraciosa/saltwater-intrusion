# ---
# jupyter:
#   jupytext:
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

# %% [markdown]
# ## Darcy buoyancy sign-convention test
#
# Dense blob at centre of unit box. No external forcing — only buoyancy.
# Correct physics: dense fluid should **sink** (v_y < 0 at blob centre).
#
# We test two permeability sign conventions to find the correct one.

# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
res = 24
meshbox = uw.meshing.UnstructuredSimplexBox(
    minCoords=(0., 0.), maxCoords=(1., 1.),
    cellSize=1./res, regular=False, qdegree=3
)

# %%
q_soln = uw.discretisation.MeshVariable("Q", meshbox, meshbox.dim, degree=2)
h_soln = uw.discretisation.MeshVariable("H", meshbox, 1, degree=2, continuous=True)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree=3)

# Dense blob: C=1 in centre square, 0 elsewhere
x, y = meshbox.N.x, meshbox.N.y
blob = sympy.Piecewise(
    (1., (x >= 0.35) & (x <= 0.65) & (y >= 0.35) & (y <= 0.65)),
    (0., True)
)
c_soln.data[...] = uw.function.evaluate(blob, c_soln.coords).reshape(-1, 1)

# %%
# Density ratio driving buoyancy  (0 for fresh, 0.025 for pure salt)
rho_fresh = 1000.
rho_salt  = 1025.
grav_term = (rho_fresh + (rho_salt - rho_fresh) * c_soln.sym[0] - rho_fresh) / rho_fresh
# simplifies to 0.025 * C

# %%
def run_darcy(kappa_sign, label):
    """
    kappa_sign = +1 or -1.
    s = [0, -grav_term] in both cases.
    Reports v_y at the blob centre (should be < 0 for correct physics).
    """
    darcy = uw.systems.SteadyStateDarcy(
        mesh=meshbox, h_Field=h_soln, v_Field=q_soln, verbose=False
    )
    darcy.constitutive_model = uw.constitutive_models.DarcyFlowModel
    darcy.constitutive_model.Parameters.permeability  = float(kappa_sign) * 1.
    darcy.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T
    darcy.tolerance = 1e-8
    darcy._v_projector.smoothing = 1e-6

    # Fix gauge: h = 0 on Bottom (one Dirichlet BC needed for uniqueness)
    darcy.add_dirichlet_bc(0., "Bottom")
    # No-flow on all other walls
    darcy.add_natural_bc(0., "Top")
    darcy.add_natural_bc(0., "Left")
    darcy.add_natural_bc(0., "Right")

    darcy.solve()

    # Sample v_y near blob centre (0.5, 0.5)
    centre = np.array([[0.5, 0.5]])
    vy_centre = float(uw.function.evaluate(q_soln.sym[1], centre).flat[0])
    vx_centre = float(uw.function.evaluate(q_soln.sym[0], centre).flat[0])

    print(f"\n--- kappa = {kappa_sign:+d} ({label}) ---")
    print(f"  v at blob centre:  vx = {vx_centre:+.4e},  vy = {vy_centre:+.4e}")
    if vy_centre < 0:
        print("  => vy < 0: dense blob SINKS  ✓ (physically correct)")
        print(f"vy at centre: {vy_centre}")
    else:
        print("  => vy > 0: dense blob FLOATS ✗ (wrong sign)")

    del darcy
    return vy_centre

# %%
print("Testing buoyancy sign convention for SteadyStateDarcy + DarcyFlowModel")
print("s = [0, -grav_term],  grav_term = 0.025*C")

vy_neg = run_darcy(-1, "current Henry-problem-manual-nondim setting")
vy_pos = run_darcy(+1, "proposed fix")

# %%
print("\n=== CONCLUSION ===")
if vy_pos < 0 and vy_neg > 0:
    print("permeability = +1  is CORRECT (blob sinks)")
    print("permeability = -1  is WRONG   (blob floats) — fix the Henry files")
elif vy_neg < 0 and vy_pos > 0:
    print("permeability = -1  is CORRECT (blob sinks) — current setting is fine")
    print("permeability = +1  is WRONG   (blob floats)")
else:
    print(f"Unexpected: vy(-1)={vy_neg:+.4e}, vy(+1)={vy_pos:+.4e} — check BCs")

# %%
