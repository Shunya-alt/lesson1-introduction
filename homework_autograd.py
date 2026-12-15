## Задание 2: Автоматическое дифференцирование
import torch
import math

print("2.1 Простые вычисления с градиентами")

# 2.1.1 Создайте тензоры x, y, z с requires_grad=True
x = torch.tensor(1.0, requires_grad=True)
y = torch.tensor(2.0, requires_grad=True)
z = torch.tensor(3.0, requires_grad=True)

# 2.1.2 Вычислите функцию: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
f = x**2 + y**2 + z**2 + 2 * x * y * z
print(f"2.1.2 f = {f.item():.4f}")

# 2.1.3 Найдите градиенты по всем переменным
f.backward()
print("\n2.1.3 Градиенты (autograd):")
print(f"  df/dx = {x.grad.item():.4f}")
print(f"  df/dy = {y.grad.item():.4f}")
print(f"  df/dz = {z.grad.item():.4f}")

# 2.1.4 Проверьте результат аналитически
# df/dx = 2x + 2yz
# df/dy = 2y + 2xz
# df/dz = 2z + 2xy
print("\n2.1.4 Аналитически:")
print(f"  df/dx = 2x + 2yz = {2*x.item() + 2*y.item()*z.item():.4f}")
print(f"  df/dy = 2y + 2xz = {2*y.item() + 2*x.item()*z.item():.4f}")
print(f"  df/dz = 2z + 2xy = {2*z.item() + 2*x.item()*y.item():.4f}")


print("2.2 Градиент функции потерь (MSE)")

# Данные
x_data = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_true = torch.tensor([2.0, 4.0, 6.0, 8.0])

# 2.2.1 Параметры линейной модели y = w*x + b
w = torch.tensor(0.5, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# 2.2.2 Предсказание и MSE
y_pred = w * x_data + b
mse = ((y_pred - y_true) ** 2).mean()
print(f"y_pred = {y_pred.detach().numpy()}")
print(f"2.2.2 MSE = {mse.item():.4f}")

# 2.2.3 Градиенты по w и b
mse.backward()
print(f"\n2.2.3 dMSE/dw = {w.grad.item():.4f}")
print(f"2.2.3 dMSE/db = {b.grad.item():.4f}")

# Аналитическая проверка
n = len(x_data)
err = y_pred.detach() - y_true
dw_analytic = (2 / n) * (err * x_data).sum().item()
db_analytic = (2 / n) * err.sum().item()
print(f"\nАналитически: dMSE/dw = {dw_analytic:.4f}, dMSE/db = {db_analytic:.4f}")


print("2.3 Цепное правило")

# 2.3.1 Реализуйте составную функцию: f(x) = sin(x^2 + 1)
x = torch.tensor(1.5, requires_grad=True)
f = torch.sin(x**2 + 1)
f.backward()
print(f"2.3.1 f = sin(x^2+1) при x={x.item()}: {f.item():.6f}")

# 2.3.2 Найдите градиент df/dx
print(f"2.3.2 df/dx (autograd) = {x.grad.item():.6f}")

# Аналитически: df/dx = cos(x^2 + 1) * 2x
df_analytic = math.cos(x.item()**2 + 1) * 2 * x.item()
print(f"Аналитически df/dx = cos(x^2+1)*2x = {df_analytic:.6f}")

# 2.3.3 Проверьте результат с помощью torch.autograd.grad
x2 = torch.tensor(1.5, requires_grad=True)
f2 = torch.sin(x2**2 + 1)
grad = torch.autograd.grad(f2, x2)[0]
print(f"2.3.3 torch.autograd.grad df/dx = {grad.item():.6f}")