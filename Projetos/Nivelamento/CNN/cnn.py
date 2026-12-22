import os
import numpy as np
import matplotlib.pyplot as plt
np.random.seed(0)

os.makedirs("imagens", exist_ok=True)

NOMES_CLASSE = {1.0: 'Vertical', 0.0: 'Horizontal'}


def GerarAmostra():
    imagem_amostra = np.random.rand(6, 6) * 0.1
    posicao_linha = np.random.randint(1, 5)
    if np.random.rand() < 0.5:
        imagem_amostra[:, posicao_linha] += 1.0
        rotulo = 1.0
    else:
        imagem_amostra[posicao_linha, :] += 1.0
        rotulo = 0.0
    return imagem_amostra, rotulo


amostras_treino = [GerarAmostra() for _ in range(80)]
amostras_teste = [GerarAmostra() for _ in range(18)]

input = np.array([a for a, _ in amostras_treino])
output = np.array([r for _, r in amostras_treino])
input_teste = np.array([a for a, _ in amostras_teste])
output_teste = np.array([r for _, r in amostras_teste])

aprendizado = 0.1

historico_custo = []

epocas = 500

kernel = np.random.randn(3, 3) * 0.5
vies_convolucao = 0.0
peso = np.random.randn(4) * 0.5
vies = 0.0

kernel_inicial = kernel.copy()   
peso_inicial = peso.copy()       

print("Kernel inicial:\n", kernel, "\nPesos iniciais:", peso, "Bias inicial:", vies)


def SomaPonderada(a, b):

    soma = 0
    for ai, bi in zip(a, b):
        soma += ai * bi
    return soma


def Sigmoide(z):
    return 1 / (1 + np.exp(-z))


def DerivadaSigmoide(a):
    return a * (1 - a)


def FuncAtivacao(a):
    return 1 if a >= 0.5 else 0

def Convolucao2D(imagem, filtro):

    altura_filtro, largura_filtro = filtro.shape
    altura_imagem, largura_imagem = imagem.shape
    saida = np.zeros((altura_imagem - altura_filtro + 1, largura_imagem - largura_filtro + 1))

    for linha in range(saida.shape[0]):
        for coluna in range(saida.shape[1]):
            janela = imagem[linha:linha+altura_filtro, coluna:coluna+largura_filtro]
            saida[linha, coluna] = SomaPonderada(janela.flatten(), filtro.flatten())

    return saida


def MaxPooling(mapa_ativacao, tamanho_janela=2):

    altura_mapa, largura_mapa = mapa_ativacao.shape
    saida_pooling = np.zeros((altura_mapa // tamanho_janela, largura_mapa // tamanho_janela))
    mascara_maximo = np.zeros_like(mapa_ativacao)

    for linha in range(0, altura_mapa, tamanho_janela):
        for coluna in range(0, largura_mapa, tamanho_janela):
            janela = mapa_ativacao[linha:linha+tamanho_janela, coluna:coluna+tamanho_janela]
            indice_maximo = np.unravel_index(np.argmax(janela), janela.shape)
            saida_pooling[linha // tamanho_janela, coluna // tamanho_janela] = janela[indice_maximo]
            mascara_maximo[linha + indice_maximo[0], coluna + indice_maximo[1]] = 1

    return saida_pooling, mascara_maximo


def PropagacaoDireta(imagem):

    saida_convolucao = Convolucao2D(imagem, kernel) + vies_convolucao
    saida_relu = np.maximum(0, saida_convolucao)
    saida_pooling, mascara_maximo = MaxPooling(saida_relu)
    vetor_achatado = saida_pooling.flatten()
    z = SomaPonderada(vetor_achatado, peso) + vies
    a = Sigmoide(z)                  

    return {'imagem': imagem, 'saida_convolucao': saida_convolucao, 'saida_pooling': saida_pooling,
            'mascara_maximo': mascara_maximo, 'vetor_achatado': vetor_achatado, 'saida_densa': a}


def Retropropagacao(cache, erro):

    gradiente = erro * DerivadaSigmoide(cache['saida_densa'])

    # Camada densa
    grad_peso = cache['vetor_achatado'] * gradiente
    grad_vies = gradiente
    grad_vetor = peso * gradiente

    # Achatamento (desfaz o reshape)
    grad_pooling = grad_vetor.reshape(cache['saida_pooling'].shape)

    # MaxPool: só propaga o gradiente no valor máximo
    grad_relu = np.kron(grad_pooling, np.ones((2, 2))) * cache['mascara_maximo']

    # ReLU
    grad_convolucao = grad_relu * (cache['saida_convolucao'] > 0)

    # Convolução
    grad_vies_convolucao = grad_convolucao.sum()
    grad_kernel = Convolucao2D(cache['imagem'], grad_convolucao)

    return grad_kernel, grad_vies_convolucao, grad_peso, grad_vies


def PlotarAmostras(amostras, titulo, caminho, colunas=6, predicoes=None):

    quantidade = len(amostras)
    linhas_grade = int(np.ceil(quantidade / colunas))
    figura, eixos = plt.subplots(linhas_grade, colunas, figsize=(2.2 * colunas, 2.7 * linhas_grade),
                                 layout='constrained')
    eixos = np.atleast_1d(eixos).ravel()

    for i, eixo in enumerate(eixos):
        eixo.axis('off')
        if i >= quantidade:
            continue
        imagem_plot, rotulo_plot = amostras[i]
        eixo.imshow(imagem_plot, cmap='gray', vmin=0, vmax=1.1, interpolation='nearest')
        if predicoes is None:
            eixo.set_title(f'#{i + 1}: {NOMES_CLASSE[rotulo_plot]}', fontsize=10)
        else:
            classe_prevista = float(FuncAtivacao(predicoes[i]))
            acertou = classe_prevista == rotulo_plot
            eixo.set_title(f'Real: {NOMES_CLASSE[rotulo_plot]}\nPrev.: {NOMES_CLASSE[classe_prevista]} ({predicoes[i]:.2f})',
                           fontsize=9, color='green' if acertou else 'red')

    figura.suptitle(titulo, fontsize=14)
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


def CNN(input):
    global kernel, vies_convolucao, peso, vies

    for n in range(epocas):
        custo = 0

        for i, j in zip(input, output):

            cache = PropagacaoDireta(i)
            a = cache['saida_densa']
            erro = j - a

            grad_kernel, grad_vies_convolucao, grad_peso, grad_vies = Retropropagacao(cache, erro)

            kernel += aprendizado * grad_kernel
            vies_convolucao += aprendizado * grad_vies_convolucao
            peso += aprendizado * grad_peso
            vies += aprendizado * grad_vies

            custo += erro ** 2

        historico_custo.append(custo)

        if n % 20 == 0:
            print("Epoca:{} Custo:{}".format(n, custo))

    print("\nKernel final:\n", kernel, "\nPesos finais:", peso, "Bias final:", vies)


PlotarAmostras(amostras_treino[:18], 'Imagens de treino (18 de 60)', 'imagens/cnn/Imagens_treino.png')

CNN(input)

acertos = 0
for i, j in zip(input, output):
    a = PropagacaoDireta(i)['saida_densa']
    acertos += FuncAtivacao(a) == j
print(f"\nPerda final: {historico_custo[-1]:.4f} | acurácia (treino): {acertos / len(input):.0%}")

print("\nTestes:")
predicoes_teste = []
acertos = 0
for idx, (i, j) in enumerate(zip(input_teste, output_teste)):
    a = PropagacaoDireta(i)['saida_densa']
    predicoes_teste.append(a)
    acertos += FuncAtivacao(a) == j
    print(f"#{idx + 1} -> saída sigmoide: {a:.4f} -> classe: {FuncAtivacao(a)} (real: {int(j)})")

acuracia_teste = acertos / len(input_teste)
print(f"acurácia (teste): {acuracia_teste:.0%}")

PlotarAmostras(amostras_teste, f'Imagens de teste — acurácia: {acuracia_teste:.0%}',
               'imagens/cnn/Imagens_teste.png', predicoes=predicoes_teste)

epocas_eixo = np.arange(1, len(historico_custo) + 1)

figura, eixo = plt.subplots(figsize=(7, 4.5), layout='constrained')  
eixo.plot(epocas_eixo, historico_custo)
eixo.set_xlabel('Época')
eixo.set_ylabel('Custo (escala log)')
eixo.set_title(f'Curva de aprendizado - CNN logística ({len(historico_custo)} épocas)')
eixo.set_yscale('log')   
eixo.set_xlim(1, len(historico_custo))
eixo.set_xticks([1] + list(range(100, len(historico_custo) + 1, 100)))
eixo.grid(alpha=0.3, which='both')
figura.savefig('imagens/cnn/Curva_perda.png', dpi=150)   
plt.close(figura)