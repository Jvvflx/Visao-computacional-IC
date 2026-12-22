# import numpy as np
# import matplotlib.pyplot as plt


# x_0 = np.array([0, 0, 1])
# y_0 = np.array([0, 1, 0])

# x_1 = np.array([1])
# y_1 = np.array([1])

# plt.scatter(x_0, y_0, color = 'red', label='Grupo A')
# plt.scatter(x_1, y_1, color = 'blue', label='Grupo B')
# plt.legend()

# x_eixo = np.linspace(-0.5, 1.5, 100)
# y_eixo = -(0.5 * x_eixo + (-0.75)) / 0.5

# plt.plot(x_eixo, y_eixo, color='black', label='W*')
# plt.legend()
# plt.xlim(-0.5, 1.5)
# plt.ylim(-0.5, 1.5)
# plt.xlabel('x0')
# plt.ylabel('x1')
# plt.savefig('plot.png')


# Gamma

# import numpy as np
# import matplotlib.pyplot as plt


# x_0 = np.array([0, 0, 1])
# y_0 = np.array([0, 1, 0])

# x_1 = np.array([1])
# y_1 = np.array([1])

# plt.scatter(x_0, y_0, color='red', label='Grupo A')
# plt.scatter(x_1, y_1, color='blue', label='Grupo B')
# plt.legend()

# # reta separadora (w* = [0.5, 0.5], b = -0.75)
# w = np.array([0.5, 0.5])
# b = -0.75

# x_eixo = np.linspace(-0.5, 1.5, 100)
# y_eixo = -(w[0] * x_eixo + b) / w[1]

# plt.plot(x_eixo, y_eixo, color='black', label='W*')
# plt.legend()

# # calculo de gamma (margem)
# # gamma = menor valor de y_i * (w . x_i + b) / ||w||  entre todos os pontos
# pontos = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
# labels = np.array([-1, -1, -1, 1])  # Grupo A = -1, Grupo B = +1

# norma_w = np.linalg.norm(w)
# margens = labels * (pontos @ w + b) / norma_w
# gamma = margens.min()

# print("Margens de cada ponto:", margens)
# print(f"gamma = {gamma:.4f}")

# # reta mostrando a margem gamma (distancia minima ponto-reta)
# # desloca a reta central para cima e para baixo por gamma
# y_eixo_sup = -(w[0] * x_eixo + (b - norma_w * gamma)) / w[1]
# y_eixo_inf = -(w[0] * x_eixo + (b + norma_w * gamma)) / w[1]

# plt.plot(x_eixo, y_eixo_sup, color='gray', linestyle='--', label='Margem gamma')
# plt.plot(x_eixo, y_eixo_inf, color='gray', linestyle='--')
# plt.legend()

# plt.xlim(-0.5, 1.5)
# plt.ylim(-0.5, 1.5)
# plt.xlabel('x0')
# plt.ylabel('x1')
# plt.savefig('plot.png')



# Raio

# import numpy as np
# import matplotlib.pyplot as plt


# x_0 = np.array([0, 0, 1])
# y_0 = np.array([0, 1, 0])

# x_1 = np.array([1])
# y_1 = np.array([1])

# plt.scatter(x_0, y_0, color='red', label='Grupo A')
# plt.scatter(x_1, y_1, color='blue', label='Grupo B')
# plt.legend()

# # raio R: maior norma entre os pontos de entrada
# pontos = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
# R = np.max(np.linalg.norm(pontos, axis=1))
# print(f"R = {R:.4f}")

# # circulo de raio R centrado na origem
# theta = np.linspace(0, 2 * np.pi, 200)
# x_circulo = R * np.cos(theta)
# y_circulo = R * np.sin(theta)

# plt.plot(x_circulo, y_circulo, color='black', linestyle='--', label=f'Raio R = {R:.4f}')
# plt.scatter([0], [0], color='black', marker='x', label='Origem')
# plt.legend()

# plt.xlim(-0.5, 1.5)
# plt.ylim(-0.5, 1.5)
# plt.xlabel('x0')
# plt.ylabel('x1')
# plt.gca().set_aspect('equal')
# plt.savefig('plot.png')


# Limites

import numpy as np
import matplotlib.pyplot as plt

# reta mostrando o processo da prova de convergencia: limite inferior e superior

gamma = 0.3536  # margem (menor distancia ponto-reta ao w*)
R = 1.4142      # raio (maior norma entre os x_i)

# Reta de limite inferior: cresce de forma LINEAR
# a cada erro, w_t . w* aumenta pelo menos gamma
# f(t) = t * gamma
x_eixo = np.linspace(0, 20, 100)
y_eixo_inf = x_eixo * gamma

# Reta de limite superior: cresce com RAIZ QUADRADA
# a cada erro, ||w_t||^2 aumenta no maximo R^2
# f(t) = R * sqrt(t)
y_eixo_sup = R * np.sqrt(x_eixo)

plt.plot(x_eixo, y_eixo_inf, color='blue', label='Limite inferior (t * gamma)')
plt.plot(x_eixo, y_eixo_sup, color='orange', label='Limite superior (R * sqrt(t))')
plt.legend()

# ponto onde os dois limites se cruzam = numero maximo de erros (t_max)
t_max = (R / gamma) ** 2
plt.axvline(t_max, color='black', linestyle=':')

plt.xlim(0, 20)
plt.ylim(0, 7)
plt.xlabel('t')
plt.ylabel('f(t)')
plt.savefig('plot.png')