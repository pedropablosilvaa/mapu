"""Loops that numba compiles when it is installed (``pip install mapu[fast]``).

Every function here also runs without numba and gives the same result, so it
may only use what numba supports.
"""

import numpy as np

try:
    from numba import njit
except ImportError:  # an optional dependency
    njit = None

HAVE_NUMBA = njit is not None


def compiled(function):
    """Compile ``function`` on first use, and keep the result on disk."""
    return njit(cache=True)(function) if HAVE_NUMBA else function


# -- null models ---------------------------------------------------------------
# ``out`` is a matrix, or a list of lists because Python reads those faster.
# ``i, j`` are rows and ``k, m`` columns of random submatrices. Functions start
# at the submatrix ``at`` and return what is left to do and where they stopped.


@compiled
def quasiswap(out, i, j, k, m, at, excess):
    """Make a table binary; ``excess`` is what its cells have above 1."""
    while excess and at < len(i):
        first, second = out[i[at]], out[j[at]]
        p, q = k[at], m[at]
        a, b, c, d = first[p], first[q], second[p], second[q]
        # Never increase the sum of squares, which is least for 0/1 data
        if a > 0 and d > 0 and a + d - b - c >= 2:
            first[p], first[q], second[p], second[q] = a - 1, b + 1, c + 1, d - 1
            excess += (b > 0) + (c > 0) - (a > 1) - (d > 1)
        at += 1
    return excess, at


@compiled
def quasiswap_count(out, i, j, k, m, at, missing):
    """Swap counts until ``missing`` more cells are occupied."""
    while missing and at < len(i):
        first, second = out[i[at]], out[j[at]]
        p, q = k[at], m[at]
        a, b, c, d = first[p], first[q], second[p], second[q]
        at += 1
        move = min(a, d)
        if move == 0:
            continue
        gain = (b == 0) + (c == 0) - (a == move) - (d == move)
        # Accept steps towards the target, and neutral ones to avoid dead ends
        if gain == 0 or ((gain > 0) == (missing > 0) and abs(gain) <= abs(missing)):
            first[p], first[q] = a - move, b + move
            second[p], second[q] = c + move, d - move
            missing -= gain
    return missing, at


@compiled
def swap(out, i, j, k, m, at, steps):
    """Make ``steps`` checkerboard swaps in a binary matrix."""
    while steps and at < len(i):
        first, second = out[i[at]], out[j[at]]
        p, q = k[at], m[at]
        if first[p] and second[q] and not first[q] and not second[p]:
            first[p], first[q], second[p], second[q] = 0, 1, 1, 0
            steps -= 1
        at += 1
    return steps, at


@compiled
def tswap(out, i, j, k, m, at, steps):
    """Try ``steps`` submatrices, swapping those that allow it."""
    while steps and at < len(i):
        first, second = out[i[at]], out[j[at]]
        p, q = k[at], m[at]
        a, b, c, d = first[p], first[q], second[p], second[q]
        if a != b and a == d and b == c:
            first[p], first[q], second[p], second[q] = b, a, a, b
        steps -= 1
        at += 1
    return steps, at


@compiled
def swap_count(out, i, j, k, m, at, steps):
    """Make ``steps`` swaps of counts that keep margins and fill."""
    while steps and at < len(i):
        first, second = out[i[at]], out[j[at]]
        p, q = k[at], m[at]
        a, b, c, d = first[p], first[q], second[p], second[q]
        at += 1
        move = min(a, d)
        if move and (b == 0) + (c == 0) == (a == move) + (d == move):
            first[p], first[q] = a - move, b + move
            second[p], second[q] = c + move, d - move
            steps -= 1
    return steps, at


# -- multidimensional scaling --------------------------------------------------


@compiled
def isotonic(y, weights):
    """Closest non-decreasing sequence, by pooling adjacent violators."""
    n = len(y)
    mean, weight = np.empty(n), np.empty(n)
    size = np.empty(n, dtype=np.int64)
    top = -1
    for i in range(n):
        top += 1
        mean[top], weight[top], size[top] = y[i], weights[i], 1
        while top > 0 and mean[top - 1] >= mean[top]:
            total = weight[top - 1] + weight[top]
            mean[top - 1] = (
                mean[top - 1] * weight[top - 1] + mean[top] * weight[top]
            ) / total
            weight[top - 1] = total
            size[top - 1] += size[top]
            top -= 1
    out, start = np.empty(n), 0
    for block in range(top + 1):
        for i in range(start, start + size[block]):
            out[i] = mean[block]
        start += size[block]
    return out


@compiled
def stress_loops(flat, k, ii, jj, diss, starts, form, weak, linear):
    """Stress and its gradient, with explicit loops for numba."""
    pairs, n = len(ii), len(flat) // k
    dist = np.empty(pairs)
    for p in range(pairs):
        total = 0.0
        for axis in range(k):
            diff = flat[ii[p] * k + axis] - flat[jj[p] * k + axis]
            total += diff * diff
        dist[p] = np.sqrt(total)
    mean = dist.mean()

    if linear:
        centre = diss.mean()
        cross = square = 0.0
        for p in range(pairs):
            cross += (diss[p] - centre) * dist[p]
            square += (diss[p] - centre) ** 2
        fitted = mean + cross / square * (diss - centre)
    elif len(starts) == pairs + 1:  # no ties
        fitted = isotonic(dist, np.ones(pairs))
    elif weak:
        order = np.arange(pairs)
        for g in range(len(starts) - 1):
            low, high = starts[g], starts[g + 1]
            if high - low > 32:
                order[low:high] = low + np.argsort(dist[low:high])
                continue
            for p in range(low + 1, high):  # insertion sort: most are pairs
                q = p
                while q > low and dist[order[q - 1]] > dist[p]:
                    order[q] = order[q - 1]
                    q -= 1
                order[q] = p
        values = isotonic(dist[order], np.ones(pairs))
        fitted = np.empty(pairs)
        fitted[order] = values
    else:
        groups = len(starts) - 1
        means, sizes = np.empty(groups), np.empty(groups)
        for g in range(groups):
            sizes[g] = starts[g + 1] - starts[g]
            means[g] = dist[starts[g] : starts[g + 1]].mean()
        values = isotonic(means, sizes)
        fitted = np.empty(pairs)
        for g in range(groups):
            fitted[starts[g] : starts[g + 1]] = values[g]

    origin = 0.0 if form == 1 else mean
    raw = scale = 0.0
    for p in range(pairs):
        raw += (dist[p] - fitted[p]) ** 2
        scale += (dist[p] - origin) ** 2
    stress = np.sqrt(raw / scale)
    grad = np.zeros(n * k)
    if stress < 1e-10:
        return stress, grad
    for p in range(pairs):
        if dist[p] <= 0:
            continue
        slope = dist[p] - fitted[p] - stress**2 * (dist[p] - origin)
        slope /= scale * stress * dist[p]
        for axis in range(k):
            a, b = ii[p] * k + axis, jj[p] * k + axis
            pull = slope * (flat[a] - flat[b])
            grad[a] += pull
            grad[b] -= pull
    return stress, grad


@compiled
def _evaluate(objective, x, args):
    if objective is None:
        return stress_loops(x, *args)
    return objective(x, *args)


@compiled
def minimize_stress(x, args, max_iter, ftol, gtol, objective=None):
    """
    Minimize stress with the limited memory BFGS method.

    ``objective(x, *args)`` returns the value and the gradient; None stands for
    ``stress_loops``, because numba cannot keep on disk functions that take
    others as arguments. Steps satisfy the weak Wolfe conditions, found by
    bisection.
    """
    memory = 10
    steps = np.zeros((memory, len(x)))
    changes = np.zeros((memory, len(x)))
    curvature, alpha = np.zeros(memory), np.zeros(memory)
    stored = 0
    value, grad = _evaluate(objective, x, args)
    for _ in range(max_iter):
        if np.max(np.abs(grad)) <= gtol:
            break
        direction = -grad
        oldest = max(stored - memory, 0)
        for age in range(stored - oldest):
            s = (stored - 1 - age) % memory
            alpha[s] = np.dot(steps[s], direction) / curvature[s]
            direction = direction - alpha[s] * changes[s]
        if stored:
            last = (stored - 1) % memory
            direction = direction * (
                curvature[last] / np.dot(changes[last], changes[last])
            )
        for number in range(oldest, stored):
            s = number % memory
            beta = np.dot(changes[s], direction) / curvature[s]
            direction = direction + (alpha[s] - beta) * steps[s]
        slope = np.dot(grad, direction)
        if slope >= 0:
            direction, slope, stored = -grad, -np.dot(grad, grad), 0

        step = 1.0 if stored else min(1.0, 1.0 / np.sqrt(-slope))
        low, high = 0.0, np.inf
        for _ in range(30):
            new_x = x + step * direction
            new_value, new_grad = _evaluate(objective, new_x, args)
            if not new_value <= value + 1e-4 * step * slope:
                high = step
            elif np.dot(new_grad, direction) < 0.9 * slope:
                low = step
            else:
                break
            step = 2 * low if high == np.inf else (low + high) / 2
        if not new_value < value:
            break
        moved, turned = new_x - x, new_grad - grad
        gained = value - new_value
        size = max(abs(value), abs(new_value), 1.0)
        x, value, grad = new_x, new_value, new_grad
        product = np.dot(moved, turned)
        if product > 1e-16 * np.dot(turned, turned):
            s = stored % memory
            steps[s], changes[s], curvature[s] = moved, turned, product
            stored += 1
        if gained <= ftol * size:
            break
    return x, value
