import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2

fig, ax = plt.subplots(figsize=(8, 6))

ax.spines['left'].set_position('zero')   
ax.spines['bottom'].set_position('zero')

ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')


ax.set_xlim(-3, 3)
ax.set_ylim(-1.1, 1.1)
ax.grid(True, linestyle='--', alpha=0.6)

x_eixo = np.linspace(-3, 3, 100)
y_eixo = sigmoid(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'blue', label='Sigmoid')

y_eixo = sigmoid_derivative(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'red', label='Sigmoid`')

ax.legend(loc='upper right')
plt.savefig('sigmoid.png')

ax.clear()

ax.spines['left'].set_position('zero')   
ax.spines['bottom'].set_position('zero')

ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

ax.set_xlim(-3, 3)
ax.set_ylim(-1.1, 1.1)
ax.grid(True, linestyle='--', alpha=0.6)

x_eixo = np.linspace(-3, 3, 100)
y_eixo = relu(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'blue', label='ReLU')


y_eixo = relu_derivative(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'red', label='ReLU`')

ax.legend(loc='upper right')
plt.savefig('relu.png')


ax.clear()

ax.spines['left'].set_position('zero')   
ax.spines['bottom'].set_position('zero')

ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

ax.set_xlim(-3, 3)
ax.set_ylim(-1.1, 1.1)
ax.grid(True, linestyle='--', alpha=0.6)

x_eixo = np.linspace(-3, 3, 100)
y_eixo = tanh(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'blue', label='Tanh')

y_eixo = tanh_derivative(x_eixo)

ax.plot(x_eixo, y_eixo, color = 'red', label='Tanh`')

ax.legend(loc='upper right')
plt.savefig('tanh.png')