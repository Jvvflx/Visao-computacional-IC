import numpy as np
import matplotlib.pyplot as plt
import os

# Aplicando o perceptron ao caso do problema da conjunção AND

input = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
output = np.array([0, 0, 0, 1])
aprendizado = 1

epochs = 100

# a prova de convergencia assume w_0 = 0 (o vetor de pesos comeca no zero),
# por isso os pesos e o bias iniciam zerados aqui - assim o limite t*gamma
# pode ser comparado diretamente com w_t . w*
peso = np.zeros(2)
vies = 0.0

print("Pesos iniciais:", peso, "Bias inicial:", vies)

# --- Separador ótimo de referência w* (o mesmo usado nos exemplos da prova) ---
# w* = (0.5, 0.5), b* = -0.75  ->  satisfaz a porta AND com folga
w_star = np.array([0.5, 0.5])
b_star = -0.75
w_star_aug = np.append(w_star, b_star)   # vetor aumentado [w*, b*]
norm_w_star = np.linalg.norm(w_star_aug)

# gamma = menor distância (com margem) de qualquer ponto ao hiperplano w*
pontos_aug = input  # x0, x1
labels_pm1 = np.array([-1, -1, -1, 1])  # +1/-1 para o calculo da margem
margens = labels_pm1 * (pontos_aug @ w_star + b_star) / norm_w_star
gamma = margens.min()

print(f"\ngamma (margem de w*) = {gamma:.4f}\n")


def SomaPonderada(a, b):
    soma = 0
    for ai, bi in zip(a, b):
        soma += ai * bi
    return soma


def FuncAtivacao(z):
    # Função degrau (step function)
    return 1 if z >= 0 else 0


# pasta para salvar uma imagem por epoca
os.makedirs('epocas', exist_ok=True)

# grupos fixos para o scatter (mesmos 4 pontos do problema AND)
x_0 = np.array([0, 0, 1])
y_0 = np.array([0, 1, 0])
x_1 = np.array([1])
y_1 = np.array([1])

# historico para o grafico resumo no final
historico_t = []          # numero acumulado de erros (t)
historico_produto = []    # w_t . w* acumulado


def plot_epoca(n, t_acumulado, produto_interno, limite_inferior):
    plt.figure(figsize=(6, 6))
    plt.scatter(x_0, y_0, color='red', label='Grupo 0')
    plt.scatter(x_1, y_1, color='blue', label='Grupo 1')

    x_eixo = np.linspace(-0.5, 1.5, 100)
    # evita divisao por zero se peso[1] passar por 0 durante o treino
    if abs(peso[1]) > 1e-8:
        y_eixo = -(peso[0] * x_eixo + vies) / peso[1]
        plt.plot(x_eixo, y_eixo, color='black', label='Reta de decisão')

    plt.xlim(-0.5, 1.5)
    plt.ylim(-0.5, 1.5)
    plt.xlabel('x0')
    plt.ylabel('x1')
    plt.legend(loc='lower left', fontsize=8)

    # anotação mostrando o crescimento de pelo menos gamma
    texto = (
        f"Epoca {n}\n"
        f"t (erros acumulados) = {t_acumulado}\n"
        f"$w_t \\cdot w^*$ = {produto_interno:.4f}\n"
        f"limite inferior $t\\eta\\gamma$ = {limite_inferior:.4f}"
    )
    plt.gcf().text(0.5, 0.93, texto, ha='center', va='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    plt.title(f"Perceptron - AND - época {n}", pad=45)
    plt.savefig(f'epocas/epoca_{n:03d}.png', dpi=130, bbox_inches='tight')
    plt.close()


def Perceptron(input):
    global peso, vies

    t_acumulado = 0  # numero total de atualizacoes (erros) ate agora

    for n in range(epochs):
        custo = 0

        for i, j in zip(input, output):
            z = SomaPonderada(i, peso) + vies
            saida = FuncAtivacao(z)

            erro = j - saida

            if erro != 0:
                # Atualização (só ocorre quando ha erro de classificacao)
                peso[0] += aprendizado * erro * i[0]
                peso[1] += aprendizado * erro * i[1]
                vies += aprendizado * erro

                t_acumulado += 1

            custo += erro ** 2

        # produto interno acumulado entre o vetor atual e o vetor otimo w*
        # (normalizado por ||w*||, para comparar diretamente com t*gamma)
        w_atual_aug = np.append(peso, vies)
        produto_interno = np.dot(w_atual_aug, w_star_aug) / norm_w_star

        # o limite inferior classico assume passo unitario (w += y*x); aqui o
        # perceptron usa uma taxa de aprendizado "aprendizado", entao cada
        # atualizacao so garante um avanco de pelo menos aprendizado*gamma
        limite_inferior = t_acumulado * aprendizado * gamma

        historico_t.append(t_acumulado)
        historico_produto.append(produto_interno)

        # uma imagem para cada epoca, sempre
        plot_epoca(n, t_acumulado, produto_interno, limite_inferior)

        if n % 10 == 0:
            print(f"Epoca:{n} Custo:{custo}  t={t_acumulado}  "
                  f"w_t.w*={produto_interno:.4f}  t*eta*gamma={limite_inferior:.4f}")

        # convergiu: nenhum erro nessa epoca -> nao ha mais o que treinar
        if custo == 0:
            print(f"\nConvergiu na epoca {n}.")
            break

    print("\nPesos finais:", peso, "Bias final:", vies)


Perceptron(input)

# Testando o modelo treinado
print("\nTestes:")
for i in input:
    z = SomaPonderada(i, peso) + vies
    print(f"{i} -> {FuncAtivacao(z)}")

# --- Grafico resumo: crescimento real de w_t.w* vs o limite inferior t*gamma ---
plt.figure(figsize=(7, 6))
t_eixo = np.arange(0, historico_t[-1] + 1)
plt.plot(t_eixo, t_eixo * aprendizado * gamma, color='blue',
         label=r'Limite inferior ($t\eta\gamma$)')
plt.plot(historico_t, historico_produto, color='green', marker='o',
         markersize=3, label=r'Crescimento real ($w_t \cdot w^*$)')
plt.xlabel('t (erros acumulados)')
plt.ylabel('valor')
plt.title('Crescimento de $w_t \\cdot w^*$ comparado ao limite $t\\eta\\gamma$')
plt.legend()
plt.savefig('crescimento_gamma_resumo.png', dpi=150, bbox_inches='tight')
print("\nImagens de cada epoca salvas em 'epocas/'.")
print("Grafico resumo salvo em 'crescimento_gamma_resumo.png'.")