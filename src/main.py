import os
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import statsmodels.api as sm

np.random.seed(42)
os.makedirs("graphics", exist_ok=True)

def run_b1():
  print("===== БЛОК 1 =====")
  n = 200
  a = 0.05
  xm, s = 112.5, 21.4
  b = [60, 75, 90, 105, 120, 135, 150, 165, 180]
  o = np.array([8, 22, 44, 52, 40, 20, 10, 4])

  p = []
  for i in range(len(o)):
    p_i = stats.norm.cdf((b[i + 1] - xm) / s) - stats.norm.cdf((b[i] - xm) / s)
    p.append(p_i)

  p = np.array(p)
  e = n * p

  chi2_obs = np.sum((o - e) ** 2 / e)
  df = len(o) - 1 - 2
  chi2_crit = stats.chi2.ppf(1 - a, df)
  p_val = 1 - stats.chi2.cdf(chi2_obs, df)

  print(f"χ²_спост = {chi2_obs:.4f} | χ²_крит = {chi2_crit:.4f} | p-value = {p_val:.4f}")
  if p_val < a:
    print("Висновок: p-value < α -> H₀ відхиляємо.")
  else:
    print("Висновок: p-value >= α -> немає підстав відхиляти H₀.")

  lbls = [f"[{b[i]},{b[i+1]})" for i in range(len(o))]
  fig, ax = plt.subplots(1, 2, figsize=(13, 4))

  ax[0].plot(lbls, o, marker="o", color="b", label="Спостережувані Oᵢ")
  ax[0].plot(
      lbls, e, marker="s", color="r", linestyle="--", label="Очікувані Eᵢ"
  )
  ax[0].set_title("Блок 1: Порівняння частот Oᵢ та Eᵢ")
  ax[0].set_xlabel("Інтервали затримки (мс)")
  ax[0].set_ylabel("Частота")
  ax[0].tick_params(axis="x", labelsize=8)
  ax[0].legend()
  ax[0].grid(True)

  chi_terms = (o - e) ** 2 / e
  ax[1].plot(lbls, chi_terms, marker="s", color="g")
  ax[1].set_title("Внесок інтервалів у статистику χ²")
  ax[1].set_xlabel("Інтервали затримки (мс)")
  ax[1].set_ylabel("(Oᵢ - Eᵢ)² / Eᵢ")
  ax[1].tick_params(axis="x", labelsize=8)
  ax[1].grid(True)

  plt.tight_layout()
  plt.savefig("graphics/block1_convergence.png")
  plt.close()

def run_b3():
  print("\n===== БЛОК 3 =====")
  n = 100
  x1 = np.random.uniform(20, 90, n)
  x2 = np.random.uniform(5, 50, n)
  eps = np.random.normal(0, 4, n)
  y = 10 + 0.5 * x1 + 1.2 * x2 + eps

  X = sm.add_constant(np.column_stack((x1, x2)))
  mod = sm.OLS(y, X).fit()
  yh = mod.predict(X)
  res = y - yh

  b0, b1, b2 = mod.params
  print(f"Рівняння: Ŷ = {b0:.4f} + {b1:.4f}*X₁ + {b2:.4f}*X₂")
  print(f"R² = {mod.rsquared:.4f} | R²_adj = {mod.rsquared_adj:.4f}")
  print(f"F-критерій = {mod.fvalue:.4f} | p-value = {mod.f_pvalue:.4e}")

  plt.figure(figsize=(8, 4))
  plt.scatter(y, yh, color="purple", label="Спостереження (Y vs Ŷ)")
  plt.plot([y.min(), y.max()], [y.min(), y.max()], color="r", linestyle="--", label="Ідеальний прогноз Y = Ŷ")
  plt.title("Блок 3: Залежність прогнозу Ŷ від фактичних значень Y")
  plt.xlabel("Фактичний час відгуку Y (мс)")
  plt.ylabel("Прогнозований час Ŷ (мс)")
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.savefig("graphics/simulation_results.png")
  plt.close()

  print("\n[УСПІХ]: Блоки 1 та 3 виконано, графіки збережено в 'graphics/'!")

if __name__ == "__main__":
  run_b1()
  run_b3()