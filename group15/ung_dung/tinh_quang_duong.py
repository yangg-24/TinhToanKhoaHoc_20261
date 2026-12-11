"""Distance from velocity using two-point Gauss-Legendre quadrature.

Model: v(t) = exp(t) m/s, with t measured in seconds on [0, 1].
Run: python tinh_quang_duong.py (standard library only).
"""
import math


def gauss2(f, a, b):
    midpoint = (a + b) / 2
    half_width = (b - a) / 2
    offset = half_width / math.sqrt(3)
    t1, t2 = midpoint - offset, midpoint + offset
    approximation = half_width * (f(t1) + f(t2))
    return approximation, t1, t2


def main():
    a, b = 0.0, 1.0
    velocity = math.exp
    speed = lambda t: abs(velocity(t))

    distance, t1, t2 = gauss2(speed, a, b)
    exact = math.expm1(1)
    error = abs(exact - distance)

    print(f"Nodes: t1 = {t1:.9f} s, t2 = {t2:.9f} s")
    print(f"Gauss distance: {distance:.9f} m")
    print(f"Exact distance: {exact:.9f} m")
    print(f"Absolute error: {error:.9f} m")


if __name__ == "__main__":
    main()

