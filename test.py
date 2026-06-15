import numpy as np

z = np.array([1,2,3])
X = np.array([[4,5,6],[7,8,9]])

def kc(z, x):
    d = z - x
    return np.sum(d * d)
def kc_each(z, X):
    N = X.shape[0]
    res = np.zeros(N)
    for i in range(N):
        res[i] = kc(z, X[i])
    return res
def kc_fast(z, X):
    return np.sum(z * z) + np.sum(X * X, axis=1) - 2 * X.dot(z)
print(kc_each(z, X))
print(kc_fast(z, X))

z = np.array([[1,2,3],[4,5,6]])
X = np.array([[7,8,9],[10,11,12], [13,14,15]])
def kc2(z, X):
    M, N = z.shape[0], X.shape[0]
    res = np.zeros((M, N))
    print(res)
    for i in range(M):
        res[i] = kc_each(z[i], X)
    return res

def kc2_fast(z, X):
    return np.sum(z * z, axis=1)[:, np.newaxis] + np.sum(X * X, axis=1) - 2 * z.dot(X.T)
print(kc2(z, X))
print(kc2_fast(z, X))