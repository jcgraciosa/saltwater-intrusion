# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Henry problem with manual non-dimensionalization

# %%
res     = 16

Cdeg    = 3     # concentration degree
Hdeg    = 2     # pressure degree
Qdeg    = 2     # velocity degree 

Hcont   = True      # velocity is continuous?

# model parameters - dimensionalized 
Hright_dim      = 1.    # head at the right boundary - constant since head is a function of pos
width_dim       = 2.        # meters - width
height_dim      = 1.        # meters - height with extra 0.2 for setting flow condition
#flow_rate_dim   = 6.6e-5    # meter^2/second - original
flow_rate_dim   = 0.5 * 6.6e-5
perm_dim        = 1.0204e-9 # meter^2
porosity_dim    = 0.35      # unitless - porosity 
fresh_dens_dim  = 1000      # kg/m^3 - freshwater density
salt_dens_dim   = 1100      # kg/m^3 - saltwater density 
grav_dim        = 9.81      # m/s^2 - gravity
dyn_visc_dim    = 1e-3      # Pa.s - dynamic viscosity
mol_diff_dim    = 18.86e-6  # meters^2/s - molecular diffusion coefficient

u = uw.scaling.units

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

print(f"left hydraulic head: {Hleft_nd}")
print(f"right hydraulic head: {Hright_nd}")

# %%
grav_term

# %%
# need to be negative so it follows Darcy equation in reference
darcy_solver.constitutive_model.Parameters.permeability = -effective_perm
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T

#darcy_solver.constitutive_model.Parameters.permeability = -1. 
#darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -0.5]).T

darcy_solver.tolerance = 1e-8

# no flow - so no pressure gradient 
x, y = meshbox.N.x, meshbox.N.y 
darcy_solver.add_dirichlet_bc(Hleft_nd, "Left")
darcy_solver.add_dirichlet_bc(Hright_nd, "Right")

# darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Top")
# darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Bottom")
# darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Left")
# darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Right")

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
adv_diff_solver = uw.systems.AdvDiffusionSLCN(mesh    = meshbox,
                                              u_Field = c_soln,
                                              V_fn    = Pe_eff * q_soln.sym,
                                              order   = 1, 
                                              verbose = True
                                             )
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel


# %%
# TODO: verify the form of diffusion coefficient
adv_diff_solver.constitutive_model.Parameters.diffusivity = 1.

adv_diff_solver.tolerance = 1e-8

adv_diff_solver.add_dirichlet_bc(0., "Left")
adv_diff_solver.add_dirichlet_bc(1., "Right")
#print("Warning: both sides set to 0!!")

# %%
display(adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
# calculate dt based on non-dimensionalized values
dt_diff = meshbox.get_min_radius()**2 / (2 * 1.0)

Ctarg   = 1.0 
dt_adv  = Ctarg * meshbox.get_min_radius() / 1.0 

print(f"Diffusion dt: {dt_diff}")
print(f"Advection dt: {dt_adv}")
print(f"Advection / Diffusion : {dt_adv/dt_diff}")

# %%
dt_use = dt_diff
print(f"Will use dt: {dt_use}")

# %% [markdown]
# #### Initial solves

# %%
darcy_solver.solve()

# %%
adv_diff_solver.solve(timestep = dt_use, zero_init_guess = False, verbose = False)

# %%
tot_time = 0

# %%
# visualizing part

maxsteps = 125

for i in range(maxsteps):

    adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)

    print("Done w/ advection-diffusion solve")
    
    darcy_solver.solve(verbose = False)

    print("Done w/ Darcy solve")

    tot_time += dt_use
    print(f"Iteration {i}; elapsed non-dim time: {tot_time}; elapsed dim time (hours): {tot_time * t0 / 3600}")


# %%
with meshbox.access():
    print(q_soln.data[:, 0].min(), q_soln.data[:, 0].max())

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
# plot the horizontal velocity as a function of z 
x_eval = np.linspace(0, width_nd, 100)
y_eval = 0.5 * height_nd * np.ones_like(x_eval)
xy_eval = np.vstack([x_eval, y_eval]).T

q_eval = uw.function.evaluate(q_soln.sym[0], xy_eval)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(dpi = 100)
ax.plot(x_eval, q_eval, "-o", lw = 1, ms = 1.5)
ax.hlines(flow_rate_dim/q0, 0, width_nd)


