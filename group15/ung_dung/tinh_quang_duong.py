"""Compare midpoint, Simpson, and two-point Gauss for distance from velocity.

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

    middle = (a + b) / 2
    midpoint_distance = (b - a) * speed(middle)
    simpson_distance = (b - a) / 6 * (speed(a) + 4 * speed(middle) + speed(b))
    gauss_distance, t1, t2 = gauss2(speed, a, b)
    exact = math.expm1(1)

    print(f"Gauss nodes: t1 = {t1:.9f} s, t2 = {t2:.9f} s")
    print(f"Exact distance: {exact:.9f} m")
    print(f"{'Method':<18} {'Nodes':>5} {'Distance (m)':>14} {'Abs. error (m)':>16}")
    results = [
        ("Midpoint", 1, midpoint_distance),
        ("Simpson", 3, simpson_distance),
        ("Gauss (2-point)", 2, gauss_distance),
    ]
    for method, nodes, distance in results:
        print(f"{method:<18} {nodes:>5} {distance:>14.9f} {abs(exact - distance):>16.9f}")


if __name__ == "__main__":
    main()

