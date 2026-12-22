import numpy as np

# Aplicando o perceptron ao caso do problema da conjunção AND

input = np.array([[0,0],[0,1],[1,0],[1,1]])
output = np.array([0,0,0,1])
aprendizado = 0.1

historico_custo = []

epochs = 100

peso = np.random.random(2)
vies = np.random.random()

print("Pesos iniciais:", peso, "Bias inicial:", vies)


def SomaPonderada(a, b):
    
    soma = 0
    for ai, bi in zip(a,b):
        soma += ai * bi
    return soma

def FuncAtivacao(z):
    # Função degrau (step function)
    return 1 if z >= 0 else 0

def Perceptron(input):
    global peso, vies

    for n in range(epochs):
        custo = 0
        
        for i, j in zip(input, output):
            z = SomaPonderada(i, peso) + vies
            saida = FuncAtivacao(z)
            
            erro = j - saida

            # Backpropagation
            peso[0] += aprendizado * erro * i[0]
            peso[1] += aprendizado * erro * i[1]
            vies += aprendizado * erro
        
            custo += erro ** 2 
        
        historico_custo.append(custo)
        
        
        if n % 10 == 0:
            print("Epoca:{} Custo:{}".format(n, custo))
                
    print("\nPesos finais:", peso, "Bias final:", vies)
    
Perceptron(input)

# Testando o modelo treinado
print("\nTestes:")
for i in input:
    z = SomaPonderada(i, peso) + vies
    print(f"{i} -> {FuncAtivacao(z)}")
    
    
    
import matplotlib.pyplot as plt


x_0 = np.array([0, 0, 1])
y_0 = np.array([0, 1, 0])

x_1 = np.array([1])
y_1 = np.array([1])

# plt.scatter(x_0, y_0, color = 'red', label='Grupo 0')
# plt.scatter(x_1, y_1, color = 'blue', label='Grupo 1')
# plt.legend()

# # Reta de decisão: w0*x0 + w1*x1 + b = 0  =>  x1 = -(w0*x0 + b)/w1
# x_eixo = np.linspace(-0.5, 1.5, 100)
# y_eixo = -(peso[0] * x_eixo + vies) / peso[1]

# plt.plot(x_eixo, y_eixo, color='black', label='Reta de decisão')
# plt.xlim(-0.5, 1.5)
# plt.ylim(-0.5, 1.5)
# plt.xlabel('x0')
# plt.ylabel('x1')
# plt.savefig('plot.png')



plt.plot(historico_custo)
plt.xlabel('Época')
plt.ylabel('Custo')
plt.title('Curva de aprendizado - Perceptron')
plt.savefig('plot.png')