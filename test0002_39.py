from underworld import UWGeodynamics as GEO
from underworld import visualisation as vis
from underworld import swarm
from mpi4py import MPI
import numpy as np
import underworld.function as fn
import os

u = GEO.UnitRegistry

velocity = 0.3 * u.centimeter / u.year
model_length = 120. * u.kilometer
bodyforce = 3000 * u.kilogram / u.metre**3 * 9.81 * u.meter / u.second**2

KL = model_length
Kt = KL / velocity
KM = bodyforce * KL**2 * Kt**2

GEO.scaling_coefficients["[length]"] = KL
GEO.scaling_coefficients["[time]"]   = Kt
GEO.scaling_coefficients["[mass]"]   = KM

output_dir = "test0002_39_outputs"

Model = GEO.Model(
    elementRes=(300, 150), 
    minCoord=(  0. * u.kilometer, -20. * u.kilometer), 
    maxCoord=(120. * u.kilometer,  40. * u.kilometer), 
    gravity=(0.0, -9.81 * u.meter / u.second**2),
    outputDir=output_dir,
)

air        = Model.add_material(name="Air",      shape=GEO.shapes.Layer2D(top=Model.top, bottom=Model.bottom))
sandShape  = GEO.shapes.Polygon([(0.* u.kilometer,0.* u.kilometer), (120.* u.kilometer,0.* u.kilometer), (120.* u.kilometer, -20.* u.kilometer), (0.* u.kilometer, -20.* u.kilometer)])

sand       = Model.add_material(name="sandShape",  shape=sandShape)
sediment   = Model.add_material(name="Sediment")

air.density       =    1. * u.kilogram / u.metre**3
sand.density      = 2700. * u.kilogram / u.metre**3
sediment.density  = 2300. * u.kilogram / u.metre**3

air.viscosity        = 1.0e18 * u.pascal * u.second
sand.viscosity       = 5.0e24 * u.pascal * u.second
sediment.viscosity   = 1.0e22 * u.pascal * u.second

mu      = 3e10 * u.pascal
dt_e    = 9e4 * u.year

sand.elasticity = GEO.Elasticity(shear_modulus=mu, observation_time=dt_e)

sandPlasticity = GEO.DruckerPrager(cohesion=5000000. * u.pascal,
                                     cohesionAfterSoftening=5000000. * u.pascal,
                                     frictionCoefficient=0.6,
                                     frictionAfterSoftening=0.10,
                                     epsilon1 = 0.0,
                                     epsilon2 = 0.3
                                   )
sand.plasticity  = sandPlasticity

v_vertical   = 0.1 * u.cm/u.year
x_left  = GEO.nd( 0. * u.kilometer)
x_right = GEO.nd(60. * u.kilometer)

bottom_conditions = fn.branching.conditional([
    (x_left < Model.x < x_right, GEO.nd(v_vertical)),
    (True, 0.0)
])

Model.set_velocityBCs(
    left   =[0.0, 0.0], 
    right  =[0.0, 0.0],
    bottom =[0.0, bottom_conditions]
)

Model.minViscosity = 1.0e18 * u.pascal * u.second
Model.maxViscosity = 1.0e25 * u.pascal * u.second

Model.surfaceProcesses = GEO.surfaceProcesses.Badlands(airIndex=[air.index], sedimentIndex=sediment.index,
                                          XML="./badlands0002_39.xml", outputDir="test0002_39_badlands", aspectRatio2d=0.25,
                                          surfElevation= 0, resolution=0.25 * u.kilometer, checkpoint_interval=0.05 * u.megayears)

def plasticStrain_correction( ): 
    condition = [
        ((GEO.nd(0. * u.kilometer) < Model.x < GEO.nd(60. * u.kilometer)),0.0),
        (True, Model.plasticStrain)
    ]
    Model.plasticStrain.data[:]=fn.branching.conditional(condition).evaluate(Model.swarm) 
    return
Model.post_solve_functions["A"]=plasticStrain_correction

Model.solver.set_inner_method("mumps")
Model.solver.set_penalty(1e6)
GEO.rcParams["initial.nonlinear.tolerance"]=1e-3
GEO.rcParams["nonlinear.tolerance"]=1e-3
GEO.rcParams["nonlinear.max.iterations"] = 30
GEO.rcParams["initial.nonlinear.max.iterations"] = 30
GEO.rcParams["default.outputs"]= ["temperature","pressureField","strainRateField","velocityField","projStressField","projTimeField", "projMaterialField","projViscosityField","projStressField","projPlasticStrain","projDensityField","projStressTensor"]

Model.init_model(pressure="lithostatic")

Model.run_for(
    GEO.nd(6e6 * u.years),
    dt = GEO.nd(2000 * u.year),
    checkpoint_interval = 5e5 * u.years, 
    restartStep = 0
)