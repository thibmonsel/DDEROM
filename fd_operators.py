import numpy as np


def fd_gradient(n, dx=1):
    """Returns the gradient linear operator for a 1D vector with periodic boundary conditions
        grad(u) = L * u
        where L = [u_{1} - u_{-1}, u_{0} - u_{1}, ... u{1}- u_{n}]
    Args:
        n (int): number of elements in the vector
        dx (float): spacing between the elements

    Returns:
        np.array: finite difference gradient operator ie ui' = ui+1 - ui-1 / 2h
    """
    a = np.diag(-np.ones(n))
    a = np.roll(a, -1, axis=1)
    b = np.diag(np.ones(n))
    b = np.roll(b, 1, axis=1)
    return (a + b) / (2 * dx)


def fd_advection(n, dx=1):
    """Returns the advection non linear operator with is the dot product of the gradient operator with the vector.
    adv(u) = u dot (L @ u). One must rewrite this dot product as a matrix multiplication. This is done by creating a
    3D tensor as below"""
    op = np.zeros((n, n, n))
    diag = fd_gradient(n, dx)
    for i in range(n):
        op[i, i] = diag[i]
    return op


def fd_laplacian(n, dx=1):
    """Returns the laplacian linear operator for a 1D vector with periodic boundary conditions
        \Delta(u) = L * u
    Args:
        n (int): number of elements in the vector
        dx (float): spacing between the elements

    Returns:
        np.array: finite difference gradient operator ie ui' = -2*ui + ui+1 + ui-1 / dx**2
    """

    a = np.diag(np.ones(n))
    a = np.roll(a, -1, axis=1)
    b = np.diag(np.ones(n))
    b = np.roll(b, 1, axis=1)
    return (-2 * np.diag(np.ones(n)) + a + b) / (dx**2)


def fd_laplacian_squared(n, dx=1):
    """Returns the laplacian squared linear operator for a 1D vector with periodic boundary conditions"""
    return fd_laplacian(n, dx) @ fd_laplacian(n, dx)


# a = np.arange(5)
# # print(fd_laplacian_squared(5))
# # print(FD_squared_laplacian(5, 4))

# # print(FD_gradient(5, 4), fd_gradient(5))
# print(FD_gradient(5, 4))
# print("\n\n\n\n")
# print(fd_advection(5) == FD_gradient(5, 4))
