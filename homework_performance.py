## Задание 3: Сравнение производительности CPU vs CUDA
import torch
import time

print(f"CUDA доступна: {torch.cuda.is_available()}")


print("3.1 Подготовка данных")

# 3.1.1 Создание больших матрицы заданных размеров
shapes = [
    (64, 1024, 1024),
    (128, 512, 512),
    (256, 256, 256),
]
tensors = []
for shape in shapes:
    t = torch.randn(*shape)
    tensors.append(t)
    print(f"Создан тензор shape={shape}, numel={t.numel():,}")

# Для демонстрации операций возьмём 2D-матрицы 2048x2048
M = torch.randn(2048, 2048)
N = torch.randn(2048, 2048)


print("3.2 Функции измерения времени")

def measure_cpu(func, *args):
    """Измеряет время выполнения функции на CPU (в миллисекундах)"""
    start = time.perf_counter()
    func(*args)
    end = time.perf_counter()
    return (end - start) * 1000


def measure_gpu(func, *args):
    """Измеряет время выполнения функции на GPU с помощью torch.cuda.Event.
    Возвращает время в миллисекундах или None, если CUDA недоступна."""
    if not torch.cuda.is_available():
        return None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    func(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


print("3.3 Сравнение операций CPU vs CUDA")

operations_cpu = {
    "Матричное умножение": lambda: torch.matmul(M, N),
    "Сложение": lambda: M + N,
    "Умножение": lambda: M * N,
    "Транспонирование": lambda: M.T,
    "Сумма": lambda: M.sum(),
}

print(f"{'Операция':<25} | {'CPU (мс)':>10} | {'GPU (мс)':>10} | {'Ускорение':>10}")
print("-" * 65)

for name, op in operations_cpu.items():
    # 3.3.1 Время на CPU
    cpu_time = measure_cpu(op)

    # 3.3.2 Время на GPU
    if torch.cuda.is_available():
        M_gpu = M.cuda()
        N_gpu = N.cuda()
        gpu_ops = {
            "Матричное умножение": lambda: torch.matmul(M_gpu, N_gpu),
            "Сложение": lambda: M_gpu + N_gpu,
            "Умножение": lambda: M_gpu * N_gpu,
            "Транспонирование": lambda: M_gpu.T,
            "Сумма": lambda: M_gpu.sum(),
        }
        gpu_time = measure_gpu(gpu_ops[name])

        # 3.3.3 Ускорение (speedup)
        speedup = cpu_time / gpu_time if gpu_time else float("nan")
        # 3.3.4 Вывод в табличном виде
        print(f"{name:<25} | {cpu_time:>10.2f} | {gpu_time:>10.2f} | {speedup:>9.2f}x")
    else:
        print(f"{name:<25} | {cpu_time:>10.2f} | {'N/A':>10} | {'N/A':>10}")


print("3.4 Анализ результатов")
print("""
1. Какие операции получают наибольшее ускорение на GPU?
   Матричное умножение и поэлементные операции (сложение, умножение)
     лучше всего параллелятся, поэтому на GPU дают максимальный прирост.

2. Почему некоторые операции могут быть медленнее на GPU?
   Транспонирование и мелкие операции могут быть медленнее из-за
     накладных расходов на запуск ядра (kernel launch) и синхронизацию.

3. Как размер матриц влияет на ускорение?
   Чем больше размер, тем сильнее проявляется параллелизм GPU.
     На маленьких матрицах накладные расходы могут съесть выигрыш.

4. Что происходит при передаче данных между CPU и GPU?
   Копирование по шине PCIe занимает время, поэтому данные лучше
     один раз перенести на GPU и считать там, минимизируя обмен.
""")