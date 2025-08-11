# %%
import underworld3 as uw
import sympy
import numpy as np

# %%
import sys
sys.float_info

# %% [markdown]
# ### Implementation of the Henry problem

# %%
res   = 16
Qdeg  = 3     # quadrature degree
Cdeg  = 3     # concentration degree
Pdeg  = 1     # pressure degree
Vdeg  = 2     # velocity degree 
Pcont = True  # velocity is continuous?
case_num = 1

mesh_type = "simp_irreg" # or simp_reg, struct_quad

apply_ndim = True

# model parameters - dimensionalized
width_dim      = 3          # meters - width
height_dim     = 1          # meters - height
fresh_rech_dim = 6.6        # m^2/s
perm_dim       = 1.0204e-9  # m^2    
porosity_dim   = 0.35       # no dim - porosity
fresh_dens_dim = 1000       # kg/m^3 - freshwater density 
salt_dens_dim  = 1025       # kg/m^3 - saltwater density
grav_dim       = 9.81       # m/s^2 - gravitational acceleration
dyn_visc_dim   = 10**-3     # Pa.s - dynamic viscosity

# case 1
if case_num == 1:
    mol_diff_dim   = 18.86e-6   # m^2/s - molecular diffusion coefficient
    long_disp_dim  = 0          # m  
    trans_disp_dim = 0          # m   
# case 2
elif case_num == 2:
    mol_diff_dim   = 9.43e-8   # m^2/s - molecular diffusion coefficient
    long_disp_dim  = 0.1       # m  
    trans_disp_dim = 0.01      # m   
# case 3
elif case_num == 3:
    mol_diff_dim   = 9.43e-8   # m^2/s - molecular diffusion coefficient
    long_disp_dim  = 0.001       # m  
    trans_disp_dim = 0.0001      # m   


# %%
# non-dimensionalize the parameters
# unit registry for ease in converting between units
u = uw.scaling.units

ndim = uw.scaling.non_dimensionalise
dim  = uw.scaling.dimensionalise 

KL = height_dim * u.meter
Kt = KL * KL / (mol_diff_dim * u.meter**2/u.second)
KM = (salt_dens_dim * u.kilogram/(u.meter**3)) * KL**3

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
    fresh_rech_nd   = ndim(fresh_rech_dim * u.meter**2 / u.second)
    mol_diff_nd     = ndim(mol_diff_dim * u.meter**2/u.second)
    perm_nd         = ndim(perm_dim * u.meter**2)          
    porosity_nd     = ndim(porosity_dim)  
    fresh_dens_nd   = ndim(fresh_dens_dim * u.kilogram / u.meter**3)
    salt_dens_nd    = ndim(salt_dens_dim * u.kilogram / u.meter**3)
    grav_nd         = ndim(grav_dim * u.meter / u.second**2)      
    long_disp_nd    = ndim(long_disp_dim * u.meter)
    trans_disp_nd   = ndim(trans_disp_dim * u.meter)
    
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
    long_disp_nd    = long_disp_dim
    trans_disp_nd   = trans_disp_dim
    
    dyn_visc_nd     = dyn_visc_dim
    
if apply_ndim:
    print("APPLIED NON-DIMENSIONALIZATION")
else:
    print("DID NOT APPLY NON-DIMENSIONALIZATION")
    
print(f"width dim: {width_dim}; width non-dim: {width_nd}")
print(f"height dim: {height_dim}; height non-dim: {height_nd}")
print(f"freshwater recharge dim: {fresh_rech_dim}; freshwater recharge non-dim: {fresh_rech_nd}")
print(f"molecular diffusion dim: {mol_diff_dim}; molecular diffusion non-dim: {mol_diff_nd}")
print(f"permeability dim: {perm_dim}; permeability non-dim: {perm_nd}")
print(f"porosity dim: {porosity_dim}; porosity non-dim: {porosity_nd}")
print(f"freshwater density dim: {fresh_dens_dim}; freshwater density non-dim: {fresh_dens_nd}")
print(f"saltwater density dim: {salt_dens_dim}; saltwater density non-dim: {salt_dens_nd}")
print(f"gravity dim: {grav_dim}; gravity non-dim: {grav_nd}")
print(f"longitudinal dispersivity dim: {long_disp_dim}; longitudinal dispersivity non-dim: {long_disp_nd}")
print(f"transverse dispersivity dim: {trans_disp_dim}; transverse dispersivity non-dim: {trans_disp_nd}")

print("\n")
print(f"dynamic viscosity dim: {dyn_visc_dim}; dynamic viscosity non-dim: {dyn_visc_nd}")
        

# %%
# create mesh
minX, maxX = 0, width_nd
minY, maxY = 0, height_nd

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
v_soln = uw.discretisation.MeshVariable("U", meshbox, meshbox.dim, degree = Vdeg)
p_soln = uw.discretisation.MeshVariable("P", meshbox, 1, degree = Pdeg, continuous = Pcont)
c_soln = uw.discretisation.MeshVariable("C", meshbox, 1, degree = Cdeg)

# %%
# define expression for density as a function of concentration

rho_expr = fresh_dens_nd + (salt_dens_nd - fresh_dens_nd) * c_soln.sym[0]

rho_expr

# %%
darcy_solver = uw.systems.SteadyStateDarcy(mesh    = meshbox, 
                                           h_Field = p_soln, 
                                           v_Field = v_soln, 
                                           verbose = True)

darcy_solver.constitutive_model = uw.constitutive_models.DarcyFlowModel
darcy_solver.petsc_options.delValue("ksp_monitor")

# %%
darcy_solver.constitutive_model.Parameters.permeability = - fresh_dens_nd * grav_nd * perm_nd / dyn_visc_nd

darcy_solver.constitutive_model.Parameters.s = sympy.Matrix([0, - fresh_dens_nd * grav_nd * perm_nd * (rho_expr - fresh_dens_nd)/ (dyn_visc_nd * fresh_dens_nd)]).T

darcy_solver.tolerance = 1e-12

# hydrostatic pressure
x, y = meshbox.N.x, meshbox.N.y 
hydrostatic_pressure = salt_dens_nd * grav_nd * (height_nd - y)
darcy_solver.add_dirichlet_bc([hydrostatic_pressure], "Right")

darcy_solver.add_natural_bc([fresh_rech_nd, None], "Left")
darcy_solver.add_natural_bc([None, 0.], "Top")
darcy_solver.add_natural_bc([None, 0.], "Bottom")

darcy_solver._v_projector.smoothing = 1.0e-6

darcy_solver.petsc_options.setValue("snes_monitor", None)

# %%
display(darcy_solver.constitutive_model.Parameters.permeability.sym)
display(darcy_solver.constitutive_model.Parameters.s.sym)

# %%
adv_diff_solver = uw.systems.AdvDiffusionSLCN(mesh    = meshbox,
                                              u_Field = c_soln,
                                              V_fn    = v_soln.sym / porosity_nd,
                                              order   = 1, 
                                              verbose = True
                                             )
adv_diff_solver.constitutive_model = uw.constitutive_models.DiffusionModel

# %%
# TODO: verify the form of diffusion coefficient
if case_num == 1:
    adv_diff_solver.constitutive_model.Parameters.diffusivity = mol_diff_nd # NOTE: this is just for case 1
else:
    print("Need to handle case not equal to 1!!!")

adv_diff_solver.tolerance = 1e-12

# expression for the boundary condition
adv_diff_solver.add_dirichlet_bc(0., "Left")
adv_diff_solver.add_dirichlet_bc(1., "Right")

# %%
maxsteps = 10

# %%
darcy_solver.solve()

# %%
darcy_solver.add_dirichlet_bc?

# %%
for i in range(maxsteps):
    print(i)
    dt_use = adv_diff_solver.estimate_dt()
    adv_diff_solver.solve(timestep = dt_use, zero_init_guess = True, verbose = False)

    print("Done w/ advection-diffusion solve")
    
    darcy_solver.solve()

    print("Done w/ Darcy solve")

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(dpi = 100)
with meshbox.access():
    ax.scatter(c_soln.coords[:, 0], c_soln.coords[:, 1], c = c_soln.data[:, 0], s = 1)

    ax.set_aspect("equal")

# %%
adv_diff_solver.solve?

# %%
# create solver 
darcy_solver = uw.systems.SteadyStateDarcy?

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
darcy_solver.

# %%



