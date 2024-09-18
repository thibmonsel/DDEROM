from .data_generation import (
    check_split_indices as check_split_indices,
    compare_statistics as compare_statistics,
)
from .data_generation import (
    run_collocated as run_collocated,
    generate_kol_data as generate_kol_data,
)

from .models import (
    fd_advection as fd_advection,
    fd_laplacian as fd_laplacian,
    fd_laplacian_squared as fd_laplacian_squared,
)
from .models import ParametricKS as ParametricKS
from .models import PODBasis as PODBasis
from .models import QuadraticGalerkinROM as QuadraticGalerkinROM
from .models import (
    DDEROM as DDEROM,
    ODEROM as ODEROM,
    NODE as NODE,
    NDDE as NDDE,
    Unet2015 as Unet2015,
    DDELinearROMKol as DDELinearROMKol,
    ODELinearROMKol as ODELinearROMKol,
)
from .models import to_tensor as to_tensor

from .trainer import ODETrainer as ODETrainer
from .trainer import DDETrainer as DDETrainer
from .trainer import BaseTrainer as BaseTrainer
from .trainer import LinearDDETrainer as LinearDDETrainer
from .trainer import LinearODETrainer as LinearODETrainer
