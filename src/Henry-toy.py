# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Henry problem - toy version
# - Uses a mesh with internal boundary to set flux boundary condition on one end
# - By flux, this means the flow is constant

# %%
res   = 16
Qdeg  = 3     # quadrature degree
Cdeg  = 3     # concentration degree

Pdeg  = 1     # pressure degree
Vdeg  = 2     # velocity degree 

Pcont = True  # velocity is continuous?

mesh_type = "simp_irreg" # or simp_reg, struct_quad

# model parameters 
width   = 1
height  = 3

Aval    = 0.1
Dval    = 1
alpha   = 0.2    
rho0    = 1.   
grav    = 1.


# %%
# # create mesh
minX, maxX = 0, width
minY, maxY = 0, height

meshbox = uw.meshing.BoxInternalBoundary(elementRes = (1./res, 1./res),
                                      zelementRes   = (1./res, 1./res),
                                      minCoords     = (minX, minY),
                                      maxCoords     = (maxX, maxY),
                                      zintCoord     = 0.5,
                                      #degree        =1,
                                      #qdegree=2
                                      simplex       = True)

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
0.025*80

# %%
meshbox.view()

# %%
# create mesh variables
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree = Vdeg)
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree = Pdeg, continuous = Pcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree = Cdeg)

# %%
# define expression for density as a function of concentration

rho_expr = rho0 * (1 + alpha * c_soln.sym[0])

rho_expr

# %%
darcy_solver = uw.systems.SteadyStateDarcy(mesh    = meshbox, 
                                           h_Field = p_soln, 
                                           v_Field = v_soln, 
                                           verbose = True)

darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

# %%
darcy_solver.constitutive_model.Parameters.permeability = Aval
#darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, rho_expr * grav]).T

# NOTE: set in the x direction since mesh is rotated
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([rho_expr * grav, 0]).T

darcy_solver.tolerance = 1e-6

# no flow - so no pressure gradient 
x, y = meshbox.N.x, meshbox.N.y 

# NOTE: set in the x direction since mesh is rotated

darcy_solver.add_dirichlet_bc(10., "Internal")
darcy_solver.add_dirichlet_bc(5., "Top")
darcy_solver.add_dirichlet_bc([rho_expr * grav * (1. - x)], "Top")

#darcy_solver.add_dirichlet_bc([rho_expr * grav * (1. - y)], "Bottom")

# darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Top")
# darcy_solver._v_projector.add_dirichlet_bc((None, 0.0), "Bottom")
# darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Left")
# darcy_solver._v_projector.add_dirichlet_bc((0.0, None), "Right")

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
adv_diff_solver.constitutive_model.Parameters.diffusivity = Dval

adv_diff_solver.tolerance = 1e-6

# expression for the boundary condition
adv_diff_solver.add_dirichlet_bc(0., "Internal")
adv_diff_solver.add_dirichlet_bc(1.2, "Bottom")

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

    scalar_actor = pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="P",
                show_edges=True, use_transparency=False, opacity=1)

    vec_actor = pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=0.1, opacity=1)

    pl.show(cpos="xy")

# %%



