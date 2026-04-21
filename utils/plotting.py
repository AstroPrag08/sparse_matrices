# utils/plotting.py

import matplotlib.pyplot as plt


# ============================================================
# Helper
# ============================================================

def _finalize_plot(title, xlabel, ylabel, save_path):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)

    plt.show()
    plt.close()


# ============================================================
# 1. Basic Line Plot
# ============================================================

def plot_line(x, y, title="", xlabel="", ylabel="", label=None, save_path=None):
    """
    Plot a single line
    """

    plt.figure()

    # sort for consistency
    paired = sorted(zip(x, y))
    x_sorted, y_sorted = zip(*paired)

    if label:
        plt.plot(x_sorted, y_sorted, marker='o', label=label)
        plt.legend()
    else:
        plt.plot(x_sorted, y_sorted, marker='o')

    _finalize_plot(title, xlabel, ylabel, save_path)


# ============================================================
# 2. Multiple Line Plot
# ============================================================

def plot_multiple_lines(x, y_dict, title="", xlabel="", ylabel="", save_path=None):
    """
    Plot multiple lines
    """

    plt.figure()

    for label, y in y_dict.items():
        paired = sorted(zip(x, y))
        x_sorted, y_sorted = zip(*paired)

        plt.plot(x_sorted, y_sorted, marker='o', label=label)

    plt.legend()
    _finalize_plot(title, xlabel, ylabel, save_path)


# ============================================================
# 3. Bar Chart
# ============================================================

def plot_bar(labels, values, title="", xlabel="", ylabel="", save_path=None):
    """
    Plot a bar chart
    """

    plt.figure()

    plt.bar(labels, values)

    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.4f}", ha='center', va='bottom')

    _finalize_plot(title, xlabel, ylabel, save_path)


# ============================================================
# 4. Grouped Bar Chart
# ============================================================

def plot_grouped_bar(categories, data_dict, title="", xlabel="", ylabel="", save_path=None):
    """
    Plot grouped bar chart
    """

    import numpy as np

    n = len(categories)
    k = len(data_dict)

    x = np.arange(n)
    width = 0.8 / k

    plt.figure()

    for i, (label, values) in enumerate(data_dict.items()):
        plt.bar(x + i * width, values, width=width, label=label)

    plt.xticks(x + width * (k - 1) / 2, categories)
    plt.legend()

    _finalize_plot(title, xlabel, ylabel, save_path)


# ============================================================
# 5. Runtime Scaling Plot
# ============================================================

def plot_runtime_scaling(sizes, results_dict, title="Runtime Scaling", save_path=None):
    """
    Plot runtime vs input size
    """

    plt.figure()

    for label, times in results_dict.items():
        paired = sorted(zip(sizes, times))
        x_sorted, y_sorted = zip(*paired)

        plt.plot(x_sorted, y_sorted, marker='o', label=label)

    plt.legend()
    _finalize_plot(title, "Input Size", "Runtime (seconds)", save_path)


# ============================================================
# 6. Memory Usage Plot
# ============================================================

def plot_memory_usage(labels, memory_values, title="Memory Usage", save_path=None):
    """
    Plot memory usage comparison
    """

    plt.figure()

    plt.bar(labels, memory_values)

    _finalize_plot(title, "Method", "Memory (bytes)", save_path)


# ============================================================
# 7. Solver Convergence Plot
# ============================================================

def plot_convergence(iterations, residuals, title="Convergence", save_path=None):
    """
    Plot residual vs iterations (log scale)
    """

    plt.figure()

    plt.plot(iterations, residuals, marker='o')
    plt.yscale("log")

    _finalize_plot(title, "Iteration", "Residual (log scale)", save_path)


# ============================================================
# 8. Generic Benchmark Plot
# ============================================================

def plot_benchmark(results, x_key, y_key, group_key=None, title="", save_path=None):
    """
    Flexible plotting from list of dicts
    """

    plt.figure()

    if group_key is None:
        pairs = sorted((r[x_key], r[y_key]) for r in results)
        x, y = zip(*pairs)
        plt.plot(x, y, marker='o')

    else:
        groups = {}

        for r in results:
            key = r[group_key]
            groups.setdefault(key, []).append((r[x_key], r[y_key]))

        for label, pairs in groups.items():
            pairs.sort()
            x, y = zip(*pairs)
            plt.plot(x, y, marker='o', label=label)

        plt.legend()

    _finalize_plot(title, x_key, y_key, save_path)