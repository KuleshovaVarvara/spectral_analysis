import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Загрузка данных и коэффициентов из первой работы
df = pd.read_csv('variant_13.csv')
coeffs = pd.read_csv('fourier_coeffs.csv')

T = df['traffic'].values
t = df['index'].values
N = len(T)  # 500

k_vals = coeffs['k'].values
a = coeffs['a_k'].values
b = coeffs['b_k'].values
A = coeffs['A_k'].values

# --- ОБЯЗАТЕЛЬНАЯ ЧАСТЬ ---

# Задание 1. Комплексные коэффициенты c_k для k = 0..50
c = np.zeros(len(k_vals), dtype=complex)
c[0] = a[0] / 2.0
c[1:] = (a[1:] - 1j * b[1:]) / 2.0

# Задание 2. Модуль |c_k| и сравнение с амплитудой A_k
mod_c = np.abs(c)

print("k  | a_k       | b_k       | c_k (Re + Im*j)          | |c_k|     | A_k       | A_k / |c_k|")
print("-" * 96)
for idx in range(len(k_vals)):
    k = int(k_vals[idx])
    ratio = A[idx] / mod_c[idx] if mod_c[idx] != 0 else np.nan
    print(
        f"{k:2d} | {a[idx]:9.4f} | {b[idx]:9.4f} | "
        f"{c[idx].real:9.4f} {c[idx].imag:+10.4f}j | "
        f"{mod_c[idx]:9.4f} | {A[idx]:9.4f} | {ratio:11.4f}"
    )

print("\nПроверка связи |c_k| и A_k для k >= 1:")
print(f"Максимальное расхождение ||c_k| - A_k/2| для k=1..50: {np.max(np.abs(mod_c[1:] - A[1:] / 2.0)):.2e}")
print(f"Для k=0: |c_0| = {mod_c[0]:.4f}, A_0 = {A[0]:.4f}")

# График 1: Сравнение |c_k| и A_k (step2_c_vs_A.png)
plt.figure(figsize=(12, 4.5))
width = 0.4
plt.bar(k_vals[1:] - width / 2, A[1:], width=width, color='steelblue', label='Амплитуда A_k (1-я работа)')
plt.bar(k_vals[1:] + width / 2, mod_c[1:], width=width, color='darkorange', label='Модуль |c_k| (2-я работа)')
plt.title('Сравнение амплитуд A_k и модулей комплексных коэффициентов |c_k| (k = 1..50)')
plt.xlabel('k (номер гармоники)')
plt.ylabel('Значение')
plt.xticks(range(1, 51, 2))
plt.legend()
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('step2_c_vs_A.png', dpi=150)
plt.show()

# Задание 3. Ряд Лорана: первые 5 гармоник (k = 0, 1, 2, 3, 4)
T5_complex = np.zeros(N, dtype=complex)
for k in range(5):
    z_k = np.exp(1j * 2.0 * np.pi * k / N)
    T5_complex += c[k] * (z_k ** t)

print("\nПервые 5 значений комплексной модели (первые 5 гармоник, k=0..4):")
for i in range(5):
    print(f"  t={i}: {T5_complex[i].real:.4f} {T5_complex[i].imag:+.4f}j")


# --- ИДЕЯ ФИЛЬТРАЦИИ С ПОМОЩЬЮ РЯДА ЛОРАНА ---

k_anom = 7
r = 0.95

omega = 2.0 * np.pi * k_anom / N
z0 = np.exp(1j * omega)
z0_conj = np.exp(-1j * omega)

p0 = r * z0
p0_conj = r * z0_conj

p_coeffs = [1.0, -2.0 * np.cos(omega), 1.0]
q_coeffs = [1.0, -2.0 * r * np.cos(omega), r ** 2]

print("\n--- Параметры цифрового фильтра H(z) ---")
print(f"k_anom = {k_anom}, N = {N}, omega = 2*pi*{k_anom}/{N} = {omega:.6f} рад")
print(f"Нули:   z0  = {z0.real:+.6f} {z0.imag:+.6f}j, |z0|  = {abs(z0):.6f}")
print(f"        z0* = {z0_conj.real:+.6f} {z0_conj.imag:+.6f}j, |z0*| = {abs(z0_conj):.6f}")
print(f"Полюса: p0  = {p0.real:+.6f} {p0.imag:+.6f}j, |p0|  = {abs(p0):.6f}")
print(f"        p0* = {p0_conj.real:+.6f} {p0_conj.imag:+.6f}j, |p0*| = {abs(p0_conj):.6f}")
print(f"Числитель P(z):   z^2 ({p_coeffs[1]:+.6f})*z ({p_coeffs[2]:+.6f})")
print(f"Знаменатель Q(z): z^2 ({q_coeffs[1]:+.6f})*z ({q_coeffs[2]:+.6f})")

is_stable = (abs(p0) < 1.0) and (abs(p0_conj) < 1.0)
print(f"Фильтр устойчив (все полюса строго внутри |z| < 1): {is_stable}")

# График 2: Полюса и нули на комплексной плоскости (step2_pz_plane.png)
fig, ax = plt.subplots(figsize=(6, 6))
theta = np.linspace(0, 2 * np.pi, 400)

ax.plot(np.cos(theta), np.sin(theta), '--', color='gray', label='Единичная окружность (|z| = 1)')
ax.plot(r * np.cos(theta), r * np.sin(theta), ':', color='salmon', label=f'Окружность полюсов (|z| = {r})')

ax.scatter([z0.real, z0_conj.real], [z0.imag, z0_conj.imag],
           s=95, facecolors='none', edgecolors='blue', linewidths=2, label='Нули (z0, z0*)')
ax.scatter([p0.real, p0_conj.real], [p0.imag, p0_conj.imag],
           s=95, marker='x', color='red', linewidths=2, label='Полюса (p0, p0*)')

ax.axhline(0, color='black', linewidth=0.7)
ax.axvline(0, color='black', linewidth=0.7)
ax.set_aspect('equal')
ax.set_xlim(-1.25, 1.25)
ax.set_ylim(-1.25, 1.25)
ax.grid(True, alpha=0.3)
ax.set_xlabel('Re(z)')
ax.set_ylabel('Im(z)')
ax.set_title(f'Нули и полюса H(z) на комплексной плоскости (k={k_anom}, r={r})')
ax.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig('step2_pz_plane.png', dpi=150)
plt.show()