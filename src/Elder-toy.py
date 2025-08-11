# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Elder problem - toy version

# %%
res   = 32
Qdeg  = 3     # quadrature degree
Cdeg  = 3     # concentration degree

Pdeg  = 1     # pressure degree
Vdeg  = 2     # velocity degree 

Pcont = True  # velocity is continuous?

mesh_type = "simp_irreg" # or simp_reg, struct_quad

# model parameters 
width   = 2
height  = 1
Aval    = 0.1
Dval    = 1
alpha   = 0.2    
rho0    = 1.   
grav    = 1.


# %%
# create mesh
minX, maxX = 0, width
minY, maxY = 0, height

if mesh_type == "simp_reg":
    meshbox = uw.meshing.UnstructuredSimplexBox(minCoords=(minX, minY), 
                                                maxCoords=(maxX, maxY), 
                                                cellSize = 1 / res, 
                                                qdegree = Qdeg, 
                                                regular = True)
elif mesh_type == "simp_irreg":
    meshbox = uw.meshing.UnstructuredSimplexBox(minCoords=(minX, minY), 
                                                maxCoords=(maxX, maxY), 
                                                cellSize = 1 / res, 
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
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree = Pdeg, continuous = Pcont)
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree = Vdeg)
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
# Method 1 for setting free slip boundary conditions
# Set boundaries to have high boundary conditions
x, y = meshbox.N.x, meshbox.N.y
eps_pos = meshbox.get_min_radius()

#minX, maxX = 0, width
#minY, maxY = 0, height

perm_expr = sympy.Piecewise((1e-10 * Aval, x <= (minX + eps_pos)),
                            (1e-10 * Aval, x >= (maxX - eps_pos)),
                            (1e-10 * Aval, y <= (minY + eps_pos)),
                            (1e-10 * Aval, y >= (maxY - eps_pos)),
                            (Aval, True))
#perm_expr = Aval

# %%
eps_pos

# %%
darcy_solver.constitutive_model.Parameters.permeability = perm_expr
darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, rho_expr * grav]).T

darcy_solver.tolerance = 1e-6

# TODO: verify if "no flow" is correct
# this is wrong! 
# no flow - so no pressure gradient 
darcy_solver.add_dirichlet_bc(0.0, "Top")
# darcy_solver.add_dirichlet_bc(0.0, "Bottom")
# darcy_solver.add_dirichlet_bc(0.0, "Left")
# darcy_solver.add_dirichlet_bc(0.0, "Right")

# darcy_solver.add_natural_bc((0.), "Top")
# darcy_solver.add_natural_bc((0.), "Bottom")
# darcy_solver.add_natural_bc((0.), "Left")
# darcy_solver.add_natural_bc((0.), "Right")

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
# TODO: verify if limits are correct
x, y = meshbox.N.x, meshbox.N.y
c_top_bc_expr = sympy.Piecewise( (1.0, (x >= 0.25 * width) & (x <= 0.75 * width)),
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


# %%
tot_time = 0

# %%
# visualizing part

maxsteps = 10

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
    pvmesh.point_data["perm"] = vis.scalar_fn_to_pv_points(pvmesh, perm_expr)
    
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

    scalar_actor = pl.add_mesh(pvmesh, style="surface", cmap="coolwarm", edge_color="Grey", scalars="perm",
                show_edges=True, use_transparency=False, opacity=1)

    vec_actor = pl.add_arrows(velocity_points.points, velocity_points.point_data["V"], mag=10, opacity=1)

    pl.show(cpos="xy")

# %%



