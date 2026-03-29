import numpy as np

def find_sign_changes(x, y):
    """寻找函数值变号的区间"""
    sign_changes = []
    for i in range(len(y) - 1):
        if y[i] * y[i + 1] < 0:  # 变号
            sign_changes.append((x[i], x[i + 1]))
    return sign_changes

def bisection_method(f, a, b, tol=1e-5, max_iter=100):
    """二分法求解零点"""
    for _ in range(max_iter):
        c = (a + b) / 2
        if abs(f(c)) < tol or (b - a) / 2 < tol:
            return c
        if f(a) * f(c) < 0:
            b = c
        else:
            a = c
    raise ValueError("Bisection method did not converge")

def find_null_point(fun,bound):#fun:待求函数,bound:定义域(写成区间形式)
    # 区间设置
    a, b = bound[0], bound[1]
    n = 50  # 等分数
    x = np.linspace(a, b, n)
    y = fun(x)

    # 寻找变号区间
    sign_changes = find_sign_changes(x, y)
    
    # 使用二分法求解零点
    zeros = []
    for interval in sign_changes:
        zero = bisection_method(fun, interval[0], interval[1])
        zeros.append(zero)

    print("找到的零点:", zeros)
