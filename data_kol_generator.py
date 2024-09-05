import jax
import jax.numpy as jnp
import jax_cfd.base as base
import jax_cfd.collocated as collocated
import numpy as np
import xarray
from tqdm import tqdm
import os 
from data_generator import check_split_indices

funcutils = base.funcutils

def run_collocated(size, seed=0, inner_steps=25, outer_steps=100):
    density = 1.
    viscosity = 1e-3
    max_velocity = 2.0
    cfl_safety_factor = 0.5

    # Define the physical dimensions of the simulation.
    grid = base.grids.Grid((size, size),
                            domain=((0, 2 * jnp.pi), (0, 2 * jnp.pi)))

    # Choose a time step.
    dt = base.equations.stable_time_step(
        max_velocity, cfl_safety_factor, viscosity, grid)
    #   print(f"Using time step dt = {dt}")
    # Construct a random initial velocity. The `filtered_velocity_field` function
    # ensures that the initial velocity is divergence free and it filters out
    # high frequency fluctuations.
    v0 = collocated.initial_conditions.filtered_velocity_field(
        jax.random.PRNGKey(seed), grid, max_velocity)

    # Define a step function and use it to compute a trajectory.
    # For linear convection, add the argument to semi_implicit_navier_stokes:
    #   `convect=collocated.advection.convect_linear`
    step_fn = funcutils.repeated(
        collocated.equations.semi_implicit_navier_stokes(
            density=density, viscosity=viscosity, dt=dt, grid=grid),
        steps=inner_steps)
    rollout_fn = jax.jit(funcutils.trajectory(step_fn, outer_steps))
    _, trajectory = jax.device_get(rollout_fn(v0))

    # load into xarray for visualization and analysis
    ds = xarray.Dataset(
        {
            'u': (('time', 'x', 'y'), trajectory[0].data),
            'v': (('time', 'x', 'y'), trajectory[1].data),
        },
        coords={
            'x': grid.axes()[0],
            'y': grid.axes()[1],
            'time': dt * inner_steps * np.arange(outer_steps)
        }
    )
    return ds

def vorticity(ds):
    return (ds.v.differentiate('x')
          - ds.u.differentiate('y')).rename('vorticity')

def generate_kol_data(data_path, size=32):
    data_list = []
    print("We recommend providing a meaningful name for the data_path i.e `kol_32/` that would refer to a Kolmogorov flow with a grid size of 32")

    data_path_ = data_path + f"grid_{size}"
    if not os.path.exists(data_path_):
        os.makedirs(data_path_)
    else :
        print(f"Data already exists at {data_path_}")
        print("Overwriting the data")

    for i in tqdm(range(1000 + 128)): 
        ds = run_collocated(size=size, seed=i, inner_steps=1, outer_steps=100)
        data_list.append(np.array(vorticity(ds)[:]))

    data = np.stack(data_list)
    np.save(data_path_ + "/data.npy",data)
    np.save(data_path_ + "/ts.npy", np.array(ds.time))
    print("Data save to {}".format(data_path_))
    check_split_indices(data, data_path_, 1)
