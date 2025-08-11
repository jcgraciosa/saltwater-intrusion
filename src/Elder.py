# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Implementation of the Elder problem
# NOTE: Need to determine if incompressibility is already implemented

# %%
res   = 8
Qdeg  = 3     # quadrature degree
Cdeg  = 3     # concentration degree

Pdeg  = 1     # pressure degree
Vdeg  = 2     # velocity degree 
Pcont = True  # velocity is continuous?

mesh_type = "simp_irreg" # or simp_reg, struct_quad

apply_ndim = False

# model parameters - dimensionalized
width_dim      = 600        # meters - width
height_dim     = 150        # meters - height
mol_diff_dim   = 3.565e-6   # m^2/s - molecular diffusion coefficient
sol_exp_dim    = 0.2        # no dim - solutal expansion coefficient
#perm_dim       = 1e-30      # m^2    - permeability - Ra = 0
perm_dim       = 4.845e-13  # m^2    - permeability - Ra = 60, 400
porosity_dim   = 0.1        # no dim - porosity
fresh_dens_dim = 1000       # kg/m^3 - freshwater density 
salt_dens_dim  = 1200       # kg/m^3 - saltwater density
grav_dim       = 9.81       # m/s^2 - gravitational acceleration
long_disp_dim  = 0          # m     - longitudinal dispersivity; also 0.05, 0.5 
trans_disp_dim = 0          # m     - transverse dispersivity; also 0.005, 0.05

alpha_dim      = 0.2        # no dimension - for density variations

# TODO: verify the correct values of viscosity 
dyn_visc_dim   = 8.9e-4     # Pa.s - dynamic viscosity


# %%
# non-dimensionalize the parameters
# unit registry for ease in converting between units
u = uw.scaling.units

ndim = uw.scaling.non_dimensionalise
dim  = uw.scaling.dimensionalise 

KL = height_dim * u.meter
Kt = (KL * width_dim * u.meter) / (mol_diff_dim * u.meter**2 / u.second)
KM = (dyn_visc_dim * u.pascal * u.second) * KL * Kt

# KL = 1 * u.meter
# Kt = 1 * u.second
# KM = 1 * u.kilogram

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
    sol_exp_nd      = ndim(sol_exp_dim)
    perm_nd         = ndim(perm_dim * u.meter**2)          
    porosity_nd     = ndim(porosity_dim)  
    fresh_dens_nd   = ndim(fresh_dens_dim * u.kilogram / u.meter**3)
    salt_dens_nd    = ndim(salt_dens_dim * u.kilogram / u.meter**3)
    grav_nd         = ndim(grav_dim * u.meter / u.second**2)      
    long_disp_nd    = ndim(long_disp_dim * u.meter)
    trans_disp_nd   = ndim(trans_disp_dim * u.meter)
    alpha_nd        = ndim(alpha_dim)
    
    dyn_visc_nd     = ndim(dyn_visc_dim * u.pascal * u.second)
else:
    width_nd        = width_dim  
    height_nd       = height_dim    
    mol_diff_nd     = mol_diff_dim
    sol_exp_nd      = sol_exp_dim
    perm_nd         = perm_dim      
    porosity_nd     = porosity_dim
    fresh_dens_nd   = fresh_dens_dim
    salt_dens_nd    = salt_dens_dim
    grav_nd         = grav_dim     
    long_disp_nd    = long_disp_dim
    trans_disp_nd   = trans_disp_dim
    alpha_nd        = alpha_dim
    
    dyn_visc_nd     = dyn_visc_dim
    
if apply_ndim:
    print("APPLIED NON-DIMENSIONALIZATION")
else:
    print("DID NOT APPLY NON-DIMENSIONALIZATION")
    
print(f"width dim: {width_dim}; width non-dim: {width_nd}")
print(f"height dim: {height_dim}; height non-dim: {height_nd}")
print(f"molecular diffusion dim: {mol_diff_dim}; molecular diffusion non-dim: {mol_diff_nd}")
print(f"solutal expansion dim: {sol_exp_dim}; solutal expansion non-dim: {sol_exp_nd}")
print(f"permeability dim: {perm_dim}; permeability non-dim: {perm_nd}")
print(f"porosity dim: {porosity_dim}; porosity non-dim: {porosity_nd}")
print(f"freshwater density dim: {fresh_dens_dim}; freshwater density non-dim: {fresh_dens_nd}")
print(f"saltwater density dim: {salt_dens_dim}; saltwater density non-dim: {salt_dens_nd}")
print(f"gravity dim: {grav_dim}; gravity non-dim: {grav_nd}")
print(f"longitudinal dispersivity dim: {long_disp_dim}; longitudinal dispersivity non-dim: {long_disp_nd}")
print(f"transverse dispersivity dim: {trans_disp_dim}; transverse dispersivity non-dim: {trans_disp_nd}")

print("\n")
print(f"alpha dim: {alpha_dim}; alpha non-dim: {alpha_nd}")
print(f"dynamic viscosity dim: {dyn_visc_dim}; dynamic viscosity non-dim: {dyn_visc_nd}")

print("\n")
print("Equation coefficients: ")
print(f"equivalent diffusivity dim: {mol_diff_dim + long_disp_dim} ; equivalent diffusivity non-dim: {mol_diff_nd + long_disp_nd}")
print(f"equivalent permeability dim: {perm_dim / (porosity_dim * dyn_visc_dim)}; equivalent permeability non-dim: {perm_nd / (porosity_nd * dyn_visc_nd)}")
        

# %%
# create mesh
minX, maxX = 0, width_nd
minY, maxY = 0, height_nd

if mesh_type == "simp_reg":
    meshbox = uw.meshing.UnstructuredSimplexBox(minCoords=(minX, minY), 
                                                maxCoords=(maxX, maxY), 
                                                cellSize = 1 / res if apply_ndim else height_nd / res, 
                                                qdegree = Qdeg, 
                                                regular = True)
elif mesh_type == "simp_irreg":
    meshbox = uw.meshing.UnstructuredSimplexBox(minCoords=(minX, minY), 
                                                maxCoords=(maxX, maxY), 
                                                cellSize = 1 / res if apply_ndim else height_nd / res, 
                                                qdegree = Qdeg, 
                                                regular = False)
# elif mesh_type == "struct_quad":
#     meshbox = uw.meshing.StructuredQuadBox(minCoords=(minX, minY), 
#                                            maxCoords=(maxX, maxY), 
#                                            elementRes = (resolution, resolution), 
#                                            qdegree = Qdeg)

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
# create mesh variables
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree = Vdeg)
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree = Pdeg, continuous = Pcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree = Cdeg)

# %%
# define expression for density as a function of concentration

rho_expr = fresh_dens_nd * (1 + alpha_nd * c_soln.sym[0])

rho_expr

# %%
darcy_solver = uw.systems.SteadyStateDarcy(mesh    = meshbox, 
                                           h_Field = p_soln, 
                                           v_Field = v_soln, 
                                           verbose = True)

darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

# %%
darcy_solver.constitutive_model.Parameters.permeability = perm_nd / (porosity_nd * dyn_visc_nd) 
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, rho_expr * grav_nd * perm_nd / (porosity_nd * dyn_visc_nd)]).T
# NOTE: above, the negative signs were removed 

darcy_solver.tolerance = 1e-6

# TODO: verify if "no flow" is correct
# this is wrong! 
# no flow - so no pressure gradient 
darcy_solver.add_dirichlet_bc(0.0, "Top")
# NOTE: natural_bc for darcy solver

#darcy_solver.add_natural((None, 0.0), "Top")
# darcy_solver.add_dirichlet_bc(0.0, "Left")
# darcy_solver.add_dirichlet_bc(0.0, "Right")
#darcy_solver.add_dirichlet_bc(0.0, "Bottom")

# darcy_solver.add_natural_bc((0.), "Top")
# darcy_solver.add_natural_bc((0.), "Bottom")
# darcy_solver.add_natural_bc((0.), "Left")
# darcy_solver.add_natural_bc((0.), "Right")

darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Top")
darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Bottom")
darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Left")
darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Right")
darcy_solver._v_projector.smoothing = 0.

darcy_solver.petsc_options.setValue("snes_monitor", None)


# %% [markdown]
# $$
# \color{Green}{\underbrace{ \Bigl[  S_s \frac{\partial h}{\partial t} \Bigr]}_{\dot{\mathbf{f}}}} -
# \nabla \cdot
#         \color{Blue}{\underbrace{\Bigl[ \boldsymbol\kappa \nabla h  - \boldsymbol{s}\Bigr]}_{\mathbf{F}}} =
#         \color{Maroon}{\underbrace{\Bigl[ W \Bigl] }_{\mathbf{f}}}
# $$
# 
# The flux term, $\mathbf{F}$ relates the effective velocity to pressure gradients
# 
# $$
# \boldsymbol{v} = \left( \boldsymbol\kappa \nabla h  - \boldsymbol{s} \right)
# $$

# %%
display(darcy_solver.constitutive_model.Parameters.permeability.sym)
display(darcy_solver.constitutive_model.Parameters.s.sym)

# %%
adv_diff_solver = uw.systems.AdvDiffusionSLCN(mesh    = meshbox,
                                              u_Field = c_soln,
                                              V_fn    = v_soln.sym,
                                              order   = 1, 
                                              verbose = True
                                             )
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel


# %%
# TODO: verify the form of diffusion coefficient
adv_diff_solver.constitutive_model.Parameters.diffusivity = mol_diff_nd + long_disp_nd

adv_diff_solver.tolerance = 1e-6

# expression for the boundary condition
# TODO: verify if limits are correct
x, y = meshbox.N.x, meshbox.N.y
c_top_bc_expr = sympy.Piecewise( (1.0, (x >= 0.25 * width_nd) & (x <= 0.75 * width_nd)),
                                 (0, True))
                                
adv_diff_solver.add_dirichlet_bc([c_top_bc_expr], "Top")
# adv_diff_solver.add_dirichlet_bc(0., "Left")
# adv_diff_solver.add_dirichlet_bc(0., "Right")
adv_diff_solver.add_dirichlet_bc(0., "Bottom")

# %%
display(adv_diff_solver.constitutive_model.Parameters.diffusivity.sym)

# %%
dt_use = adv_diff_solver.estimate_dt()
adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)


# %%
darcy_solver.solve()

# %%
if uw.mpi.size == 1:
    
    import pyvista as pv
    import underworld3.visualisation as vis


    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    pvmesh.point_data["P"] = vis.scalar_fn_to_pv_points(pvmesh, p_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)
    
    velocity_points = vis.meshVariable_to_pv_cloud(v_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, v_soln.sym)
    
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

    pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="C",
                show_edges=False, use_transparency=False, opacity=1)

    pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=10, opacity=1)

    # pl.add_points(
    #     point_cloud,
    #     cmap="coolwarm",
    #     render_points_as_spheres=False,
    #     point_size=2,
    #     opacity=0.66,
    # )

    pl.show(cpos="xy")

# %%
maxsteps = 20
tot_time = 0

# %%
for i in range(maxsteps):
    print(i)
    dt_use = adv_diff_solver.estimate_dt()
    adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)

    print("Done w/ advection-diffusion solve")
    
    darcy_solver.solve()

    print("Done w/ Darcy solve")

# %%
if uw.mpi.size == 1:
    
    import pyvista as pv
    import underworld3.visualisation as vis

    pvmesh = vis.mesh_to_pv_mesh(meshbox)
    #pvmesh.point_data["P"] = vis.scalar_fn_to_pv_points(pvmesh, p_soln.sym)
    pvmesh.point_data["C"] = vis.scalar_fn_to_pv_points(pvmesh, c_soln.sym)
    
    velocity_points = vis.meshVariable_to_pv_cloud(v_soln)
    velocity_points.point_data["V"] = vis.vector_fn_to_pv_points(velocity_points, v_soln.sym)
    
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
                show_edges=False, use_transparency=False, opacity=1)

    vec_actor = pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=1e15, opacity=1)

    pl.show(cpos="xy")

# %%



