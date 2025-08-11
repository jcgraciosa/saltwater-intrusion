# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Henry problem with Internal Boundary
# - Uses a mesh with internal boundary to set flux boundary condition on one end
# - By flux, this means the flow is constant

# %%
res     = 32

Cdeg    = 3     # concentration degree
Hdeg    = 1     # pressure degree
Qdeg    = 2     # velocity degree 

Hcont   = True      # velocity is continuous?
use_ib  = False     # use internal boundary or not 

apply_ndim = False

# model parameters - dimensionalized 
width_dim       = 3.2 if use_ib else 3.0    # meters - width
height_dim      = 1.        # meters - height with extra 0.2 for setting flow condition
flow_rate_dim   = 6.6e-5    # meter^2/second
perm_dim        = 1.0204e-9 # meter^2
porosity_dim    = 0.35      # unitless - porosity 
fresh_dens_dim  = 1000      # kg/m^3 - freshwater density
salt_dens_dim   = 1025      # kg/m^3 - saltwater density 
grav_dim        = 9.81      # m/s^2 - gravity
dyn_visc_dim    = 1e-3      # Pa.s - dynamic viscosity

mol_diff_dim    = 18.86e-6  # meters^2/s - molecular diffusion coefficient
#mol_diff_dim    = 18.86e-5  # test
# in terms of hydraulic head
#hydro_cond_dim  = 864       # meter/DAY

# Aval    = 0.1
# Dval    = 1
# alpha   = 0.2    
# rho0    = 1.   
# grav    = 1

u = uw.scaling.units
ndim = uw.scaling.non_dimensionalise
dim  = uw.scaling.dimensionalise 


# %%
# calculate the head gradient to get the desired flow rate
#hgrad = (dyn_visc_dim * u.pascal * u.second) * (flow_rate_dim * u.meter / u.second)/((fresh_dens_dim * u.kilogram / u.meter**3) * (grav_dim * u.meter / u.second**2) * (perm_dim * u.meter**2))

hgrad = (width_dim * u.meter) * (dyn_visc_dim * u.pascal * u.second) * (flow_rate_dim * u.meter / u.second)/((fresh_dens_dim * u.kilogram / u.meter**3) * (grav_dim * u.meter / u.second**2) * (perm_dim * u.meter**2))
hgrad.to_base_units()

# %%
hgrad

# %%
KL = width_dim * u.meter
Kt = (KL * KL) / (mol_diff_dim * u.meter**2 / u.second)
KM = (dyn_visc_dim * u.pascal * u.second) * KL * Kt

print(KL)
print(Kt.to(u.day))
print(KM.to_base_units())

# %%
scaling_coefficients = uw.scaling.get_coefficients()
scaling_coefficients["[length]"] = KL
scaling_coefficients["[time]"]   = Kt
scaling_coefficients["[mass]"]   = KM
scaling_coefficients

# %%
if apply_ndim: 
    width_nd        = ndim(width_dim * u.meter)      
    height_nd       = ndim(height_dim * u.meter)     
    mol_diff_nd     = ndim(mol_diff_dim * u.meter**2/u.second)
    perm_nd         = ndim(perm_dim * u.meter**2)          
    porosity_nd     = ndim(porosity_dim)  
    fresh_dens_nd   = ndim(fresh_dens_dim * u.kilogram / u.meter**3)
    salt_dens_nd    = ndim(salt_dens_dim * u.kilogram / u.meter**3)
    grav_nd         = ndim(grav_dim * u.meter / u.second**2)      

    dyn_visc_nd     = ndim(dyn_visc_dim * u.pascal * u.second)
else:
    width_nd        = width_dim  
    height_nd       = height_dim    
    mol_diff_nd     = mol_diff_dim
    perm_nd         = perm_dim      
    porosity_nd     = porosity_dim
    fresh_dens_nd   = fresh_dens_dim
    salt_dens_nd    = salt_dens_dim
    grav_nd         = grav_dim     

    dyn_visc_nd     = dyn_visc_dim
    
if apply_ndim:
    print("APPLIED NON-DIMENSIONALIZATION")
else:
    print("DID NOT APPLY NON-DIMENSIONALIZATION")
    
print(f"width dim: {width_dim}; width non-dim: {width_nd}")
print(f"height dim: {height_dim}; height non-dim: {height_nd}")
print(f"molecular diffusion dim: {mol_diff_dim}; molecular diffusion non-dim: {mol_diff_nd}")
print(f"permeability dim: {perm_dim}; permeability non-dim: {perm_nd}")
print(f"porosity dim: {porosity_dim}; porosity non-dim: {porosity_nd}")
print(f"freshwater density dim: {fresh_dens_dim}; freshwater density non-dim: {fresh_dens_nd}")
print(f"saltwater density dim: {salt_dens_dim}; saltwater density non-dim: {salt_dens_nd}")
print(f"gravity dim: {grav_dim}; gravity non-dim: {grav_nd}")

print("\n")
print(f"dynamic viscosity dim: {dyn_visc_dim}; dynamic viscosity non-dim: {dyn_visc_nd}")

print("\n")
print("Equation coefficients: ")
print(f"equivalent diffusivity dim: {mol_diff_dim} ; equivalent diffusivity non-dim: {mol_diff_nd}")
print(f"equivalent permeability dim: {perm_dim / (porosity_dim * dyn_visc_dim)}; equivalent permeability non-dim: {perm_nd / (porosity_nd * dyn_visc_nd)}")
        

# %%
# # create mesh
minX, maxX = 0, width_nd
minY, maxY = 0, height_nd

if use_ib:
    meshbox = uw.meshing.BoxInternalBoundary(elementRes = (1./res, 1./res),
                                        ibnElementRes = (1./res, 1./res),
                                        minCoords     = (minX, minY),
                                        maxCoords     = (maxX, maxY),
                                        ibCoord       = (0.2, None),
                                        #degree        =1,
                                        #qdegree=2
                                        simplex       = True)
else:
    meshbox = uw.meshing.UnstructuredSimplexBox(minCoords = (minX, minY),
                                                maxCoords = (maxX, maxY),
                                                cellSize  = 1./res,
                                                regular   = False,
                                                qdegree   = 3
                                            )

# %%
# analyze advection- and diffusion-related parameters 
if not apply_ndim:
    darcy_const = fresh_dens_dim * grav_dim * perm_dim / dyn_visc_dim
    print(f"Darcy constant: {darcy_const}")
    print(f"Diffusion coefficient: {mol_diff_dim}")
    print(f"Peclet number from mesh cell size: {darcy_const * meshbox.get_min_radius()/mol_diff_dim}")

# %%
if not apply_ndim:
    print(f"Peclet number from recharge flow and mesh cell size: {5*(10*flow_rate_dim) * meshbox.get_min_radius()/(10*mol_diff_dim)}")
    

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

rho_expr = fresh_dens_nd + (salt_dens_nd - fresh_dens_nd) * c_soln.sym[0]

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

effective_perm = fresh_dens_nd * grav_nd * perm_nd / dyn_visc_nd 
grav_term = (rho_expr - fresh_dens_nd) * grav_nd * perm_nd / dyn_visc_nd
#saltwater_bc = y + (salt_dens_nd / fresh_dens_nd) * (height_nd - y)

print(f"Effective permeability: {effective_perm}")
# evaluate value at the "bottom" and "top"
# print(f"saltwater hydraulic minimum: {uw.function.evaluate(saltwater_bc, np.array([[width_nd, height_nd]]))}") 
# print(f"saltwater hydraulic maximum: {uw.function.evaluate(saltwater_bc, np.array([[width_nd, 0.]]))}") 

# set the hydraulic heads at the other end (proxy for the flow boundary)
if use_ib:
    h_inner = height_nd
    h_outer = h_inner + hgrad.magnitude
else:
    h_outer = height_nd + hgrad.magnitude

saltwater_bc = height_nd # in terms of hydraulic head

if use_ib:
    print(f"inner hydraulic head: {h_inner}")
print(f"left hydraulic head: {h_outer}")
print(f"right hydraulic head: {saltwater_bc}")

# %%
2500*grav_term

# %%
# need to be negative so it follows Darcy equation in reference
darcy_solver.constitutive_model.Parameters.permeability = -effective_perm
#darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -grav_term]).T
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -2500*grav_term]).T

#darcy_solver.constitutive_model.Parameters.permeability = -1. 
#darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, -0.5]).T

darcy_solver.tolerance = 1e-6

# no flow - so no pressure gradient 
x, y = meshbox.N.x, meshbox.N.y 

# NOTE: set in the x direction since mesh is rotated
if use_ib:
    darcy_solver.add_dirichlet_bc(h_inner, "Internal")

darcy_solver.add_dirichlet_bc(h_outer, "Left")
darcy_solver.add_dirichlet_bc([saltwater_bc], "Right")

#darcy_solver.add_dirichlet_bc(1., "Internal")
#darcy_solver.add_dirichlet_bc(0., "Top")
#darcy_solver.add_dirichlet_bc(1., "Bottom")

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
adv_diff_solver = uw.systems.AdvDiffusionSLCN(mesh    = meshbox,
                                              u_Field = c_soln,
                                              V_fn    = q_soln.sym / porosity_nd,
                                              order   = 1, 
                                              verbose = True
                                             )
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel


# %%
mol_diff_nd

# %%
# TODO: verify the form of diffusion coefficient
adv_diff_solver.constitutive_model.Parameters.diffusivity = 0.5
#adv_diff_solver.constitutive_model.Parameters.diffusivity = mol_diff_nd

adv_diff_solver.tolerance = 1e-6

# expression for the boundary condition
if use_ib:
    adv_diff_solver.add_dirichlet_bc(0., "Internal")
    
adv_diff_solver.add_dirichlet_bc(0., "Left")
adv_diff_solver.add_dirichlet_bc(1., "Right")

# %%
display(adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
dt_use = adv_diff_solver.estimate_dt()
adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)

# %%
darcy_solver.solve()

# %%
tot_time = 0

# %%
# visualizing part

maxsteps = 20

for i in range(maxsteps):

    dt_use = adv_diff_solver.estimate_dt()
    adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)

    print("Done w/ advection-diffusion solve")
    
    darcy_solver.solve(verbose = False)

    print("Done w/ Darcy solve")

    tot_time += dt_use
    print(f"Iteration {i}; elapsed time: {tot_time}")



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

    vec_actor = pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=20, opacity=1)

    pl.show(cpos="xy")

# %%
# plot the vertical velocity as a function of z 
x_eval = np.linspace(0, width_nd, 100)
y_eval = 0.5 * height_nd * np.ones_like(x_eval)
xy_eval = np.vstack([x_eval, y_eval]).T

q_eval = uw.function.evaluate(q_soln.sym[0], xy_eval)

import matplotlib.pyplot as plt

fig, ax = plt.subplots(dpi = 100)
ax.plot(x_eval, q_eval, "-o", lw = 1, ms = 1.5)
ax.hlines(flow_rate_dim, 0, width_nd)

# %%
h_eval = uw.function.evaluate(h_soln.sym[0], xy_eval)

fig, ax = plt.subplots(dpi = 100)
ax.plot(y_eval, h_eval, "-o", lw = 1, ms = 1.5)
#ax.hlines(flow_rate_dim, 0, height_nd)
#ax.vlines(0.2, 0, flow_rate_dim)

# %%
# check if flow value is obeyed
# check boundary conditions are correct 
# run for a lot of time steps 
# check if isochlors 


