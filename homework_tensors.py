## Задание 1: Создание и манипуляции с тензорами 
import torch


print("1.1 Создание тензоров")

# 1.1.1 Тензор размером 3x4, заполненный случайными числами от 0 до 1
t_random = torch.rand(3, 4)
print("1.1.1 Случайный 3x4 (0..1):\n", t_random)

# 1.1.2 Тензор размером 2x3x4, заполненный нулями
t_zeros = torch.zeros(2, 3, 4)
print("\n1.1.2 Нули 2x3x4:\n", t_zeros)

# 1.1.3 Тензор размером 5x5, заполненный единицами
t_ones = torch.ones(5, 5)
print("\n1.1.3 Единицы 5x5:\n", t_ones)

# 1.1.4 Тензор размером 4x4 с числами от 0 до 15 (используйте reshape)
t_arange = torch.arange(16).reshape(4, 4)
print("\n1.1.4 Числа 0..15 (4x4):\n", t_arange)


print("1.2 Операции с тензорами")

# Дано: A 3x4, B 4x3
A = torch.randn(3, 4)
B = torch.randn(4, 3)
print("A (3x4):\n", A)
print("B (4x3):\n", B)

# 1.2.1 Транспонирование тензора A
A_T = A.T
print("\n1.2.1 A транспонированный (4x3):\n", A_T)

# 1.2.2 Матричное умножение A и B
matmul_result = A @ B
print("\n1.2.2 A @ B (3x3):\n", matmul_result)

# 1.2.3 Поэлементное умножение A и транспонированного B
elem_mul = A * B.T
print("\n1.2.3 A * B.T (поэлементно, 3x4):\n", elem_mul)

# 1.2.4 Сумма всех элементов тензора A
print("\n1.2.4 Сумма всех элементов A:", A.sum().item())


print("1.3 Индексация и срезы")

# Тензор размером 5x5x5
T = torch.arange(125).reshape(5, 5, 5)
print("Тензор 5x5x5 создан, shape =", T.shape)

# 1.3.1 Первая строка
first_row = T[0, 0, :]
print("\n1.3.1 Первая строка (T[0,0,:]):\n", first_row)

# 1.3.2 Последний столбец
last_col = T[:, :, -1]
print("\n1.3.2 Последний столбец (T[:,:,-1]) shape:", last_col.shape)
print(last_col)

# 1.3.3 Подматрица 2x2 из центра тензора
center_2d = T[2, 2:4, 2:4]
print("\n1.3.3 Центральная подматрица 2x2 (T[2,2:4,2:4]):\n", center_2d)

# 1.3.4 Все элементы с чётными индексами
even = T[::2, ::2, ::2]
print("\n1.3.4 Элементы с чётными индексами shape:", even.shape)
print(even)


print("1.4 Работа с формами")

# Исходный тензор из 24 элементов
base = torch.arange(24)
print("Исходный тензор (24 элемента):", base.shape)

# Преобразования в требуемые формы
forms = [
    (2, 12),      # 1.4.1
    (3, 8),       # 1.4.2
    (4, 6),       # 1.4.3
    (2, 3, 4),    # 1.4.4
    (2, 2, 2, 3), # 1.4.5
]
for i, form in enumerate(forms, start=1):
    reshaped = base.reshape(form)
    print(f"\n1.4.{i} Форма {form}: shape = {reshaped.shape}")
    print(reshaped)