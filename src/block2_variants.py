import numpy as np
from scipy import stats

np.random.seed(42)

def run_b2_v3():
  print("===== БЛОК 2 - Варіант 3 =====")
  n1, m1, s1 = 80, 220.0, 35.0
  n2, m2, s2 = 80, 185.0, 42.0
  a = 0.05

  sp2 = ((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)
  sp = np.sqrt(sp2)
  t_obs = (m1 - m2) / np.sqrt(sp2 * (1 / n1 + 1 / n2))
  df = n1 + n2 - 2
  p_val = 2 * (1 - stats.t.cdf(abs(t_obs), df))
  d = (m1 - m2) / sp

  print(f"t_спост = {t_obs:.4f}, p-value = {p_val:.4e}, Cohen's d = {d:.4f}")
  if p_val < a:
    print("Висновок A/B: p-value < α -> H₀ відхиляємо, різниця значуща.")

  x = np.random.uniform(200, 1500, n1)
  y = 45 + 0.16 * x + np.random.normal(0, 15, n1)

  r, p_r = stats.pearsonr(x, y)
  r2 = r**2
  b1 = r * (np.std(y, ddof=1) / np.std(x, ddof=1))
  b0 = np.mean(y) - b1 * np.mean(x)

  print(f"Кореляція Пірсона r = {r:.4f}, R² = {r2:.4f}")
  print(f"Рівняння парної регресії: ŷ = {b0:.4f} + {b1:.4f}*x")

def run_b4_v3():
  print("\n===== БЛОК 4 - Варіант 3 =====")
  n = 40
  a = 0.05
  g_names = ["Chrome", "Firefox", "Safari"]
  g_means = [145, 158, 162]
  g_stds = [18, 20, 22]

  data = []
  for m, s in zip(g_means, g_stds):
    data.append(np.random.normal(m, s, n))

  f_stat, p_val = stats.f_oneway(data[0], data[1], data[2])
  print(f"Однофакторний ANOVA: F-статистика = {f_stat:.4f}, p-value = {p_val:.4e}")

  if p_val < a:
    print(
        "Висновок: p-value < 0.05 -> відхиляємо H₀, час рендерингу браузерів"
        " відрізняється."
    )
  else:
    print("Висновок: p-value >= 0.05 -> суттєвої різниці між браузерами немає.")

if __name__ == "__main__":
  run_b2_v3()
  run_b4_v3()