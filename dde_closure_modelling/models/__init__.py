from .fd_operators import (
    fd_advection as fd_advection,
    fd_laplacian as fd_laplacian,
    fd_laplacian_squared as fd_laplacian_squared,
)
from .parametric_ks import ParametricKS as ParametricKS
from .pod_basis import PODBasis as PODBasis
from .garlerkin_rom import QuadraticGalerkinROM as QuadraticGalerkinROM

from models.models import (
    DDEROM as DDEROM,
    ODEROM as ODEROM,
    NODE as NODE,
    NDDE as NDDE,
    Unet2015 as Unet2015,
    DDE_DMDROM_NS as DDE_DMDROM_NS,
    ODE_DMDROM_NS as ODE_DMDROM_NS,
)
from models.models import to_tensor as to_tensor
