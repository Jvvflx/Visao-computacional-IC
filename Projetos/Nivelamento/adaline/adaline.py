import numpy as np

# Adaline com função logística (sigmoide) aplicado ao problema da conjunção AND

input = np.array([[0,0],[0,1],[1,0],[1,1]])
output = np.array([0,0,0,1])
aprendizado = 0.1

historico_custo = []

epochs = 100

peso = np.random.random(2)
vies = np.random.random()

peso_inicial = peso.copy()   # guarda o peso antes do treino, para o gráfico
vies_inicial = vies          # guarda o bias antes do treino

print("Pesos iniciais:", peso, "Bias inicial:", vies)


def SomaPonderada(a, b):
    
    soma = 0
    for ai, bi in zip(a,b):
        soma += ai * bi
    return soma


def Sigmoide(z):
    # Função logística: transforma z em um valor entre 0 e 1
    return 1 / (1 + np.exp(-z))


def DerivadaSigmoide(a):
    # Derivada da sigmoide em função da própria saída ativada (a)
    return a * (1 - a)


def FuncAtivacao(a):
    # Função degrau aplicada sobre a saída da sigmoide (limiar em 0.5)
    return 1 if a >= 0.5 else 0


def Adaline(input):
    global peso, vies

    for n in range(epochs):
        custo = 0
        
        for i, j in zip(input, output):
            z = SomaPonderada(i, peso) + vies
            a = Sigmoide(z)          # ativação logística
            
            erro = j - a

            # Regra Delta generalizada (inclui a derivada da sigmoide)
            gradiente = erro * DerivadaSigmoide(a)

            peso[0] += aprendizado * gradiente * i[0]
            peso[1] += aprendizado * gradiente * i[1]
            vies += aprendizado * gradiente
        
            custo += erro ** 2 
        
        historico_custo.append(custo)
        
        if n % 10 == 0:
            print("Epoca:{} Custo:{}".format(n, custo))
                
    print("\nPesos finais:", peso, "Bias final:", vies)
    
Adaline(input)

# Testando o modelo treinado
print("\nTestes:")
for i in input:
    z = SomaPonderada(i, peso) + vies
    a = Sigmoide(z)
    print(f"{i} -> saída sigmoide: {a:.4f} -> classe: {FuncAtivacao(a)}")


import matplotlib.pyplot as plt

plt.plot(historico_custo)
plt.xlabel('Época')
plt.ylabel('Custo')
plt.title('Curva de aprendizado - Adaline logístico')
plt.savefig('plot.png')