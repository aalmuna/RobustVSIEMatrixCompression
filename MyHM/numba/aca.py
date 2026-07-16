import numpy as _np
from numba import njit
from MyHM.numba.utils import (
    dot,
    vdot,
    norm2,
    vnorm2,
    mean_square,
    argamax,
    argamin,
    max_pivot,
    min_pivot,
    max_pivot_e
)

# Number of consecutive epsilons reached in the algorithm before exiting:
N_CONSECUTIVE_ENDS = 2  # (INT >= 1)
# Remove extra pivots produced in consecutive terminations of the algorithms:
REMOVE_EXTRA_PIVOTS = True  # (BOOL)
# Please note that changing these variables after the function has already been compiled will not produce any changes.
# Numba considers global variables as constants.


@njit()
def ACAPP_numba(rows, cols, info, numba_assembler, epsilon=0.1, dtype=_np.complex128):
    """
    Standard Adaptive Cross Approximation (ACA) algorithm with
    partial pivoting for matrix compression.
    Uses an assembler to build the parts of the matrix that it needs.
    Accelerated with Numba.

    Parameters
    ----------
    rows : numpy.ndarray
        Row indices of the matrix block to be compressed.
    cols : numpy.ndarray
        Column indices of the matrix block to be compressed.
    info : Info_VSIE, Info_BEM
        Numba jitclass containing all the important information of the
        problem to call the assemblers and kernels
    numba_assembler : callable (@njit)
        Numba function (function decorated with numba.njit) used to
        construct the partial parts of the matrix required by the algorithm
    epsilon : float, optional
        Error value indicating when to stop compressing, by default 0.1
    dtype : _type_, optional
        Data type of the matrix values, by default numpy.complex128

    Returns
    -------
    U : numpy.ndarray
        Low-rank approximation columns vectors of the matrix (U.T @ V ~= A) or the whole original matrix A
        when the compression is not better than using the whole matrix.
    V : numpy.ndarray
        Low-rank approximation rows vectors of the matrix (U.T @ V ~= A). The array is empty when the
        compression is not better than using the whole matrix.
    """

    # Set random seed to validate results:
    _np.random.seed(0)

    m, n = len(rows), len(cols)
    i_star = 0  # Arbitrary first pivot

    # Check if it is worth to compress:
    if m * n <= m + n:
        # Return arrays:
        array_u = numba_assembler(rows, cols, info, dtype)
        array_v = _np.array([()], dtype=dtype)
        return array_u, array_v

    # Low-rank approximation vectors:
    u_vectors = []
    v_vectors = []

    # Already used pivots and iteration value:
    mask_row = _np.zeros(n, dtype=_np.bool_)
    mask_col = _np.zeros(m, dtype=_np.bool_)
    mask_row_n = 0
    mask_col_m = 0
    k = 0

    # Stopping criterion:
    Fnorm_square = 0

    # Variable to keep track of the consecutive terminations via reaching the epsilon error:
    consecutive_ends = 0

    while True:
        # Row of original matrix:
        v = numba_assembler(rows[i_star : i_star + 1], cols, info, dtype).flatten()
        mask_col[i_star] = True
        mask_col_m += 1

        for l in range(k):
            for i in range(n):
                v[i] -= u_vectors[l][i_star] * v_vectors[l][i]

        j_star, delta = max_pivot(v, mask_row)

        if delta == 0:
            if mask_col_m == m:
                if len(u_vectors) == 0:
                    # Zero matrix:
                    u_vectors.append(_np.zeros(m, dtype=dtype))  # 1xm
                    v_vectors.append(_np.zeros(n, dtype=dtype))  # 1xn
                break
            # Take random next i_star:
            i_star = _np.random.choice(_np.arange(m)[~mask_col])
            continue
        else:
            for i in range(n):
                v[i] /= delta

            # Column of original matrix:
            u = numba_assembler(rows, cols[j_star : j_star + 1], info, dtype).flatten()
            mask_row[j_star] = True
            mask_row_n += 1

            for l in range(k):
                for i in range(m):
                    u[i] -= v_vectors[l][j_star] * u_vectors[l][i]

            k += 1
            u_vectors.append(u)
            v_vectors.append(v)

        # Check if compression is still viable:
        if len(u_vectors) * m + len(v_vectors) * n > m * n:
            # Return arrays:
            array_u = numba_assembler(rows, cols, info, dtype)
            array_v = _np.array([()], dtype=dtype)
            return array_u, array_v

        # Already checked entire matrix?
        if mask_col_m == m or mask_row_n == n:
            break

        # Get next i_star:
        i_star, _ = max_pivot(u, mask_col)

        # Stopping criterion:
        norm_u = vnorm2(u)
        norm_v = vnorm2(v)
        Fnorm_square += norm_u**2 * norm_v**2
        aux = 0
        for i in range(k - 1):
            aux += vdot(u_vectors[i], u) * vdot(v_vectors[i], v)
        Fnorm_square += 2 * _np.real(aux)
        error_rel = norm_u * norm_v / _np.sqrt(Fnorm_square)

        if k == 1:
            norm_u0 = norm_u
            norm_v0 = norm_v
        error_rel2 = norm_u * norm_v / (norm_u0 * norm_v0)

        # Check relative errors:
        condition = error_rel <= epsilon and error_rel2 <= epsilon
        if condition:
            consecutive_ends += 1
            if consecutive_ends >= N_CONSECUTIVE_ENDS:
                if (
                    N_CONSECUTIVE_ENDS > 1 and REMOVE_EXTRA_PIVOTS
                ):  # Remove pivots calculated in extra iterations
                    offset = -(consecutive_ends - 1)
                    u_vectors = u_vectors[:offset]
                    v_vectors = v_vectors[:offset]
                break
        else:
            consecutive_ends = 0

    # Return arrays:
    array_u = _np.empty((len(u_vectors), m), dtype=dtype)
    array_v = _np.empty((len(v_vectors), n), dtype=dtype)
    for i in range(len(u_vectors)):
        array_u[i] = u_vectors[i]
        array_v[i] = v_vectors[i]
    return array_u, array_v


@njit()
def ACAPP_CCC_numba(
    rows, cols, info, numba_assembler, epsilon=0.1, dtype=_np.complex128
):
    """Standard ACA with partial pivoting and Combined Convergence Criterion (CCC)"""

    # Set random seed to validate results:
    _np.random.seed(0)

    m, n = len(rows), len(cols)
    i_star = 0  # Arbitrary first pivot

    # Check if it is worth to compress:
    if m * n <= m + n:
        # Return arrays:
        array_u = numba_assembler(rows, cols, info, dtype)
        array_v = _np.array([()], dtype=dtype)
        return array_u, array_v

    # Low-rank approximation vectors:
    u_vectors = []
    v_vectors = []

    # Already used pivots and iteration value:
    mask_row = _np.zeros(n, dtype=_np.bool_)
    mask_col = _np.zeros(m, dtype=_np.bool_)
    mask_row_n = 0
    mask_col_m = 0
    k = 0

    # CCC:
    # === Diagonal:
    L = max(m, n)
    extra_rows = _np.arange(L) % m
    extra_cols = _np.arange(L) % n  # -(_np.arange(L) % n) - 1
    e = _np.empty(L, dtype=dtype)
    for i in range(L):
        e[i] = numba_assembler(
            rows[extra_rows[i : i + 1]], cols[extra_cols[i : i + 1]], info, dtype
        )[0, 0]

    # Stopping criterion:
    Fnorm_square = 0

    # Variable to keep track of the consecutive terminations via reaching the epsilon error:
    consecutive_ends = 0

    while True:
        # Row of original matrix:
        v = numba_assembler(rows[i_star : i_star + 1], cols, info, dtype).flatten()
        mask_col[i_star] = True
        mask_col_m += 1

        for l in range(k):
            for i in range(n):
                v[i] -= u_vectors[l][i_star] * v_vectors[l][i]

        j_star, delta = max_pivot(v, mask_row)

        if delta == 0:
            if mask_col_m == m:
                if len(u_vectors) == 0:
                    # Zero matrix:
                    u_vectors.append(_np.zeros(m, dtype=dtype))  # 1xm
                    v_vectors.append(_np.zeros(n, dtype=dtype))  # 1xn
                break
            # Take random next i_star:
            i_star = _np.random.choice(_np.arange(m)[~mask_col])
            continue
        else:
            for i in range(n):
                v[i] /= delta

            # Column of original matrix:
            u = numba_assembler(rows, cols[j_star : j_star + 1], info, dtype).flatten()
            mask_row[j_star] = True
            mask_row_n += 1

            for l in range(k):
                for i in range(m):
                    u[i] -= v_vectors[l][j_star] * u_vectors[l][i]

            k += 1
            u_vectors.append(u)
            v_vectors.append(v)

        # Check if compression is still viable:
        if len(u_vectors) * m + len(v_vectors) * n > m * n:
            # Return arrays:
            array_u = numba_assembler(rows, cols, info, dtype)
            array_v = _np.array([()], dtype=dtype)
            return array_u, array_v

        # Already checked entire matrix?
        if mask_col_m == m or mask_row_n == n:
            break

        # Update extra pivots:
        for i in range(L):
            e[i] -= u[extra_rows[i]] * v[extra_cols[i]]

        # Get next i_star:
        i_star, _ = max_pivot(u, mask_col)

        # Stopping criterion:
        norm_u = vnorm2(u)
        norm_v = vnorm2(v)
        Fnorm_square += norm_u**2 * norm_v**2
        aux = 0
        for i in range(k - 1):
            aux += vdot(u_vectors[i], u) * vdot(v_vectors[i], v)
        Fnorm_square += 2 * _np.real(aux)
        error_rel = norm_u * norm_v / _np.sqrt(Fnorm_square)

        if k == 1:
            norm_u0 = norm_u
            norm_v0 = norm_v
        error_rel2 = norm_u * norm_v / (norm_u0 * norm_v0)

        # Check relative errors:
        condition = error_rel <= epsilon and error_rel2 <= epsilon
        if condition:
            # CCC:
            if _np.sqrt(mean_square(e) * m * n) / _np.sqrt(Fnorm_square) <= epsilon:
                consecutive_ends += 1
                if consecutive_ends >= N_CONSECUTIVE_ENDS:
                    if (
                        N_CONSECUTIVE_ENDS > 1 and REMOVE_EXTRA_PIVOTS
                    ):  # Remove extra pivots calculated in extra iterations
                        offset = -(consecutive_ends - 1)
                        u_vectors = u_vectors[:offset]
                        v_vectors = v_vectors[:offset]
                    break
            else:
                consecutive_ends = 0
                i_star = max_pivot_e(e, extra_rows, mask_col)
        else:
            consecutive_ends = 0

    # Return arrays:
    array_u = _np.empty((len(u_vectors), m), dtype=dtype)
    array_v = _np.empty((len(v_vectors), n), dtype=dtype)
    for i in range(len(u_vectors)):
        array_u[i] = u_vectors[i]
        array_v[i] = v_vectors[i]
    return array_u, array_v


@njit()
def get_a(j_pivot, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler):
    """ACA+ auxiliary function"""
    # a_pivot = M[:, j_pivot] # Column of pivot
    a_pivot = numba_assembler(rows, cols[j_pivot : j_pivot + 1], info, dtype).flatten()
    for l in range(k):
        for i in range(len(rows)):
            a_pivot[i] -= b_vectors[l][j_pivot] * a_vectors[l][i]
    return a_pivot


@njit()
def get_b(i_pivot, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler):
    """ACA+ auxiliary function"""
    # b_pivot = M[i_pivot, :] # Row of pivot
    b_pivot = numba_assembler(rows[i_pivot : i_pivot + 1], cols, info, dtype).flatten()
    for l in range(k):
        for i in range(len(cols)):
            b_pivot[i] -= a_vectors[l][i_pivot] * b_vectors[l][i]
    return b_pivot


@njit()
def ACAPlusPP_numba(
    rows, cols, info, numba_assembler, epsilon=0.1, dtype=_np.complex128
):
    """ACA+ with partial pivoting"""

    # Set random seed to validate results:
    _np.random.seed(0)

    m, n = len(rows), len(cols)

    # Check if it is worth to compress:
    if m * n <= m + n:
        # Return arrays:
        array_a = numba_assembler(rows, cols, info, dtype)
        array_b = _np.array([()], dtype=dtype)
        return array_a, array_b

    j_ref = 0  # Arbitrary choice of j_ref
    a_ref = numba_assembler(
        rows, cols[j_ref : j_ref + 1], info, dtype
    ).flatten()  # Reference column
    i_ref = argamin(a_ref)
    b_ref = numba_assembler(
        rows[i_ref : i_ref + 1], cols, info, dtype
    ).flatten()  # Reference row

    # Low-rank approximation vectors:
    a_vectors = []
    b_vectors = []

    # Already used pivots and iteration value:
    P_cols = _np.zeros(n, dtype=_np.bool_)  # mask_row
    P_rows = _np.zeros(m, dtype=_np.bool_)  # mask_col
    P_cols_n = 0
    P_rows_m = 0
    k = 0

    # Stopping criterion:
    Fnorm_square = 0

    # Variable to keep track of the consecutive terminations via reaching the epsilon error:
    consecutive_ends = 0

    while True:
        # Cross approximation step:
        i_star, delta_i = max_pivot(a_ref, P_rows)
        j_star, delta_j = max_pivot(b_ref, P_cols)

        if _np.abs(delta_i) > _np.abs(delta_j):
            b = get_b(
                i_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            P_rows[i_star] = True
            P_rows_m += 1

            j_star, delta = max_pivot(b, P_cols)
            assert delta != 0, "delta should be always !=0 in this scope (I think)"

            a = get_a(
                j_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            for i in range(m):
                a[i] /= delta
            P_cols[j_star] = True
            P_cols_n += 1
        else:
            a = get_a(
                j_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            P_cols[j_star] = True
            P_cols_n += 1

            i_star, delta = max_pivot(a, P_rows)

            if delta == 0:
                if P_cols_n == n:
                    if len(a_vectors) == 0:
                        # Zero matrix:
                        a_vectors.append(_np.zeros(m, dtype=dtype))  # 1xm
                        b_vectors.append(_np.zeros(n, dtype=dtype))  # 1xn
                    break
                continue

            b = (
                get_b(
                    i_star,
                    rows,
                    cols,
                    info,
                    dtype,
                    a_vectors,
                    b_vectors,
                    k,
                    numba_assembler,
                )
                / delta
            )
            P_rows[i_star] = True
            P_rows_m += 1

        # Save results of step:
        k += 1
        a_vectors.append(a)
        b_vectors.append(b)

        # Check if compression is still viable:
        if len(a_vectors) * m + len(b_vectors) * n > m * n:
            array_a = numba_assembler(rows, cols, info, dtype)
            array_b = _np.array([()], dtype=dtype)
            return array_a, array_b

        # Already checked entire matrix?
        if P_rows_m == m or P_cols_n == n:
            break

        # Stopping criterion:
        norm_a = vnorm2(a)
        norm_b = vnorm2(b)
        Fnorm_square += norm_a**2 * norm_b**2
        aux = 0
        for i in range(k - 1):
            aux += vdot(a_vectors[i], a) * vdot(b_vectors[i], b)
        Fnorm_square += 2 * _np.real(aux)
        error_rel = norm_a * norm_b / _np.sqrt(Fnorm_square)

        if k == 1:
            norm_a0 = norm_a
            norm_b0 = norm_b
        error_rel2 = norm_a * norm_b / (norm_a0 * norm_b0)

        # Check relative errors:
        condition = error_rel <= epsilon and error_rel2 <= epsilon
        if condition:
            consecutive_ends += 1
            if consecutive_ends >= N_CONSECUTIVE_ENDS:
                if (
                    N_CONSECUTIVE_ENDS > 1 and REMOVE_EXTRA_PIVOTS
                ):  # Remove extra pivots calculated in extra iterations
                    offset = -(consecutive_ends - 1)
                    a_vectors = a_vectors[:offset]
                    b_vectors = b_vectors[:offset]
                break
        else:
            consecutive_ends = 0

        # Update reference elements:
        for i in range(m):
            a_ref[i] -= a[i] * b[j_ref]
        for i in range(n):
            b_ref[i] -= a[i_ref] * b[i]
        if i_ref == i_star and j_ref == j_star:
            j_ref = _np.random.choice(_np.arange(n)[~P_cols])
            a_ref = get_a(
                j_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
            i_ref, _ = min_pivot(a_ref, P_rows)
            b_ref = get_b(
                i_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
        elif i_ref == i_star:
            i_ref, _ = min_pivot(a_ref, P_rows)
            b_ref = get_b(
                i_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
        elif j_ref == j_star:
            j_ref, _ = min_pivot(b_ref, P_cols)
            a_ref = get_a(
                j_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )

    # Return arrays:
    array_a = _np.empty((len(a_vectors), m), dtype=dtype)
    array_b = _np.empty((len(b_vectors), n), dtype=dtype)
    for i in range(len(a_vectors)):
        array_a[i] = a_vectors[i]
        array_b[i] = b_vectors[i]
    return array_a, array_b


@njit()
def ACAPlusPP_CCC_numba(
    rows, cols, info, numba_assembler, epsilon=0.1, dtype=_np.complex128
):
    """ACA+ with partial pivoting and Combined Convergence Criterion (CCC)"""

    # Set random seed to validate results:
    _np.random.seed(0)

    m, n = len(rows), len(cols)

    # Check if it is worth to compress:
    if m * n <= m + n:
        # Return arrays:
        array_a = numba_assembler(rows, cols, info, dtype)
        array_b = _np.array([()], dtype=dtype)
        return array_a, array_b

    j_ref = 0  # Arbitrary choice of j_ref
    a_ref = numba_assembler(
        rows, cols[j_ref : j_ref + 1], info, dtype
    ).flatten()  # Reference column
    i_ref = argamin(a_ref)
    b_ref = numba_assembler(
        rows[i_ref : i_ref + 1], cols, info, dtype
    ).flatten()  # Reference row

    # Low-rank approximation vectors:
    a_vectors = []
    b_vectors = []

    # Already used pivots and iteration value:
    P_cols = _np.zeros(n, dtype=_np.bool_)  # mask_row
    P_rows = _np.zeros(m, dtype=_np.bool_)  # mask_col
    P_cols_n = 0
    P_rows_m = 0
    k = 0

    # CCC:
    # === Diagonal:
    L = max(m, n)
    extra_rows = _np.arange(L) % m
    extra_cols = _np.arange(L) % n  # -(_np.arange(L) % n) - 1
    e = _np.empty(L, dtype=dtype)
    for i in range(L):
        e[i] = numba_assembler(
            rows[extra_rows[i : i + 1]], cols[extra_cols[i : i + 1]], info, dtype
        )[0, 0]

    # Stopping criterion:
    Fnorm_square = 0

    # Variable to keep track of the consecutive terminations via reaching the epsilon error:
    consecutive_ends = 0

    while True:
        # Cross approximation step:
        i_star, delta_i = max_pivot(a_ref, P_rows)
        j_star, delta_j = max_pivot(b_ref, P_cols)

        if _np.abs(delta_i) > _np.abs(delta_j):
            b = get_b(
                i_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            P_rows[i_star] = True
            P_rows_m += 1

            j_star, delta = max_pivot(b, P_cols)
            assert delta != 0, "delta should be always !=0 in this scope (I think)"

            a = get_a(
                j_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            for i in range(m):
                a[i] /= delta
            P_cols[j_star] = True
            P_cols_n += 1
        else:
            a = get_a(
                j_star,
                rows,
                cols,
                info,
                dtype,
                a_vectors,
                b_vectors,
                k,
                numba_assembler,
            )
            P_cols[j_star] = True
            P_cols_n += 1

            i_star, delta = max_pivot(a, P_rows)

            if delta == 0:
                if P_cols_n == n:
                    if len(a_vectors) == 0:
                        # Zero matrix:
                        a_vectors.append(_np.zeros(m, dtype=dtype))  # 1xm
                        b_vectors.append(_np.zeros(n, dtype=dtype))  # 1xn
                    break
                continue

            b = (
                get_b(
                    i_star,
                    rows,
                    cols,
                    info,
                    dtype,
                    a_vectors,
                    b_vectors,
                    k,
                    numba_assembler,
                )
                / delta
            )
            P_rows[i_star] = True
            P_rows_m += 1

        # Save results of step:
        k += 1
        a_vectors.append(a)
        b_vectors.append(b)

        # Check if compression is still viable:
        if len(a_vectors) * m + len(b_vectors) * n > m * n:
            array_a = numba_assembler(rows, cols, info, dtype)
            array_b = _np.array([()], dtype=dtype)
            return array_a, array_b

        # Already checked entire matrix?
        if P_rows_m == m or P_cols_n == n:
            break

        # Update extra pivots:
        for i in range(L):
            e[i] -= a[extra_rows[i]] * b[extra_cols[i]]

        # Stopping criterion:
        norm_a = vnorm2(a)
        norm_b = vnorm2(b)
        Fnorm_square += norm_a**2 * norm_b**2
        aux = 0
        for i in range(k - 1):
            aux += vdot(a_vectors[i], a) * vdot(b_vectors[i], b)
        Fnorm_square += 2 * _np.real(aux)
        error_rel = norm_a * norm_b / _np.sqrt(Fnorm_square)

        if k == 1:
            norm_a0 = norm_a
            norm_b0 = norm_b
        error_rel2 = norm_a * norm_b / (norm_a0 * norm_b0)

        # Check relative errors:
        condition = error_rel <= epsilon and error_rel2 <= epsilon
        if condition:
            # CCC:
            if _np.sqrt(mean_square(e) * m * n) / _np.sqrt(Fnorm_square) <= epsilon:
                consecutive_ends += 1
                if consecutive_ends >= N_CONSECUTIVE_ENDS:
                    if (
                        N_CONSECUTIVE_ENDS > 1 and REMOVE_EXTRA_PIVOTS
                    ):  # Remove extra pivots calculated in extra iterations
                        offset = -(consecutive_ends - 1)
                        a_vectors = a_vectors[:offset]
                        b_vectors = b_vectors[:offset]
                    break
            else:
                consecutive_ends = 0
                j_ref = max_pivot_e(e, extra_cols, P_cols)
                a_ref = get_a(
                    j_ref,
                    rows,
                    cols,
                    info,
                    dtype,
                    a_vectors,
                    b_vectors,
                    k,
                    numba_assembler,
                )
                i_ref, _ = min_pivot(a_ref, P_rows)
                b_ref = get_b(
                    i_ref,
                    rows,
                    cols,
                    info,
                    dtype,
                    a_vectors,
                    b_vectors,
                    k,
                    numba_assembler,
                )
                continue
        else:
            consecutive_ends = 0

        # Update reference elements:
        for i in range(m):
            a_ref[i] -= a[i] * b[j_ref]
        for i in range(n):
            b_ref[i] -= a[i_ref] * b[i]
        if i_ref == i_star and j_ref == j_star:
            j_ref = max_pivot_e(e, extra_cols, P_cols)
            a_ref = get_a(
                j_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
            i_ref, _ = min_pivot(a_ref, P_rows)
            b_ref = get_b(
                i_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
        elif i_ref == i_star:
            i_ref, _ = min_pivot(a_ref, P_rows)
            b_ref = get_b(
                i_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )
        elif j_ref == j_star:
            j_ref, _ = min_pivot(b_ref, P_cols)
            a_ref = get_a(
                j_ref, rows, cols, info, dtype, a_vectors, b_vectors, k, numba_assembler
            )

    # Return arrays:
    array_a = _np.empty((len(a_vectors), m), dtype=dtype)
    array_b = _np.empty((len(b_vectors), n), dtype=dtype)
    for i in range(len(a_vectors)):
        array_a[i] = a_vectors[i]
        array_b[i] = b_vectors[i]
    return array_a, array_b
