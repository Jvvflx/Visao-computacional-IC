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

epocas = 200

NUMERO_BLOCOS = 2          

# Convolução de entrada
kernel_entrada = np.random.randn(3, 3) * 0.5
vies_entrada = 0.0

# Cada bloco residual tem duas convoluções (a e b)
kernels_a = [np.random.randn(3, 3) * 0.3 for _ in range(NUMERO_BLOCOS)]
vieses_a = [0.0 for _ in range(NUMERO_BLOCOS)]
kernels_b = [np.random.randn(3, 3) * 0.3 for _ in range(NUMERO_BLOCOS)]
vieses_b = [0.0 for _ in range(NUMERO_BLOCOS)]

peso = np.random.randn(9) * 0.5
vies = 0.0

print("Kernel de entrada inicial:\n", kernel_entrada, "\nPesos iniciais:", peso, "Bias inicial:", vies)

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

def Convolucao2D(imagem, filtro, padding=0):

    # Padding: zeros nas bordas. Com filtro 3x3 e padding=1, a saída mantém o tamanho da entrada
    if padding > 0:
        imagem = np.pad(imagem, padding)

    altura_filtro, largura_filtro = filtro.shape
    altura_imagem, largura_imagem = imagem.shape
    saida = np.zeros((altura_imagem - altura_filtro + 1, largura_imagem - largura_filtro + 1))

    for linha in range(saida.shape[0]):
        for coluna in range(saida.shape[1]):
            janela = imagem[linha:linha+altura_filtro, coluna:coluna+largura_filtro]
            saida[linha, coluna] = SomaPonderada(janela.flatten(), filtro.flatten())

    return saida


def GradienteEntrada(grad_saida, filtro):

    # O gradiente que volta para a entrada é a convolução total do gradiente com o filtro girado 180°
    return Convolucao2D(grad_saida, np.rot90(filtro, 2), padding=1)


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


def BlocoResidualDireta(entrada, kernel_a, vies_a, kernel_b, vies_b):

    z1 = Convolucao2D(entrada, kernel_a, padding=1) + vies_a
    a1 = np.maximum(0, z1)
    z2 = Convolucao2D(a1, kernel_b, padding=1) + vies_b

    # Atalho: a própria entrada do bloco
    atalho = entrada

    # Soma dos dois caminhos e ReLU final
    soma = z2 + atalho
    saida = np.maximum(0, soma)

    return saida, {'entrada': entrada, 'z1': z1, 'a1': a1, 'z2': z2, 'atalho': atalho, 'soma': soma}


def PropagacaoDireta(imagem):

    # Convolução de entrada
    saida_convolucao = Convolucao2D(imagem, kernel_entrada, padding=1) + vies_entrada
    mapa = np.maximum(0, saida_convolucao)

    # Blocos residuais empilhados
    caches_blocos = []
    for b in range(NUMERO_BLOCOS):
        mapa, cache_bloco = BlocoResidualDireta(mapa, kernels_a[b], vieses_a[b], kernels_b[b], vieses_b[b])
        caches_blocos.append(cache_bloco)

    saida_pooling, mascara_maximo = MaxPooling(mapa)
    vetor_achatado = saida_pooling.flatten()
    z = SomaPonderada(vetor_achatado, peso) + vies
    a = Sigmoide(z)

    return {'imagem': imagem, 'saida_convolucao': saida_convolucao, 'blocos': caches_blocos,
            'saida_pooling': saida_pooling, 'mascara_maximo': mascara_maximo,
            'vetor_achatado': vetor_achatado, 'saida_densa': a}

def BlocoResidualRetro(cache, grad_saida, kernel_a, kernel_b):

    # ReLU final (depois da soma)
    grad_soma = grad_saida * (cache['soma'] > 0)

    # A soma entrega o mesmo gradiente para os dois caminhos.
    # Caminho principal: segunda convolução
    grad_vies_b = grad_soma.sum()
    grad_kernel_b = Convolucao2D(cache['a1'], grad_soma, padding=1)
    grad_a1 = GradienteEntrada(grad_soma, kernel_b)

    # ReLU do meio
    grad_z1 = grad_a1 * (cache['z1'] > 0)

    # Caminho principal: primeira convolução
    grad_vies_a = grad_z1.sum()
    grad_kernel_a = Convolucao2D(cache['entrada'], grad_z1, padding=1)
    grad_entrada_principal = GradienteEntrada(grad_z1, kernel_a)

    # Atalho: o gradiente passa direto, sem sofrer nenhuma transformação
    grad_atalho = grad_soma

    # Na entrada do bloco os dois caminhos se encontram e os gradientes são somados
    grad_entrada = grad_entrada_principal + grad_atalho

    return grad_entrada, grad_kernel_a, grad_vies_a, grad_kernel_b, grad_vies_b


def Retropropagacao(cache, erro):

    gradiente = erro * DerivadaSigmoide(cache['saida_densa'])

    # Camada densa
    grad_peso = cache['vetor_achatado'] * gradiente
    grad_vies = gradiente
    grad_vetor = peso * gradiente

    # Achatamento (desfaz o reshape)
    grad_pooling = grad_vetor.reshape(cache['saida_pooling'].shape)

    # MaxPool: só propaga o gradiente no valor máximo
    grad_mapa = np.kron(grad_pooling, np.ones((2, 2))) * cache['mascara_maximo']

    # Blocos residuais, do último para o primeiro
    grads_blocos = [None] * NUMERO_BLOCOS
    for b in reversed(range(NUMERO_BLOCOS)):
        grad_mapa, gka, gva, gkb, gvb = BlocoResidualRetro(cache['blocos'][b], grad_mapa,
                                                           kernels_a[b], kernels_b[b])
        grads_blocos[b] = (gka, gva, gkb, gvb)

    # ReLU da convolução de entrada
    grad_convolucao = grad_mapa * (cache['saida_convolucao'] > 0)

    # Convolução de entrada
    grad_vies_entrada = grad_convolucao.sum()
    grad_kernel_entrada = Convolucao2D(cache['imagem'], grad_convolucao, padding=1)

    return grad_kernel_entrada, grad_vies_entrada, grads_blocos, grad_peso, grad_vies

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

def PlotarBlocoResidual(amostras, indice_bloco, titulo, caminho):

    nomes_colunas = ['Imagem', 'Entrada do bloco', 'Caminho principal', 'Atalho', 'Soma', 'Saída (ReLU)']
    figura, eixos = plt.subplots(len(amostras), len(nomes_colunas), figsize=(2.2 * len(nomes_colunas), 2.4 * len(amostras)),
                                 layout='constrained')
    eixos = np.atleast_2d(eixos)

    for linha, (imagem_plot, rotulo_plot) in enumerate(amostras):
        bloco = PropagacaoDireta(imagem_plot)['blocos'][indice_bloco]
        mapas = [imagem_plot, bloco['entrada'], bloco['z2'], bloco['atalho'], bloco['soma'], np.maximum(0, bloco['soma'])]
        for coluna, mapa in enumerate(mapas):
            eixo = eixos[linha, coluna]
            limite = np.abs(mapa).max() + 1e-9
            eixo.imshow(mapa, cmap='RdBu', vmin=-limite, vmax=limite, interpolation='nearest')
            eixo.set_xticks([])
            eixo.set_yticks([])
            if linha == 0:
                eixo.set_title(nomes_colunas[coluna], fontsize=10)
            if coluna == 0:
                eixo.set_ylabel(NOMES_CLASSE[rotulo_plot], fontsize=10)

    figura.suptitle(titulo, fontsize=14)
    figura.savefig(caminho, dpi=150)
    plt.close(figura)

def ResNet(input):
    global kernel_entrada, vies_entrada, kernels_a, vieses_a, kernels_b, vieses_b, peso, vies

    for n in range(epocas):
        custo = 0

        for i, j in zip(input, output):

            cache = PropagacaoDireta(i)
            a = cache['saida_densa']
            erro = j - a

            grad_kernel_entrada, grad_vies_entrada, grads_blocos, grad_peso, grad_vies = Retropropagacao(cache, erro)

            kernel_entrada += aprendizado * grad_kernel_entrada
            vies_entrada += aprendizado * grad_vies_entrada

            for b in range(NUMERO_BLOCOS):
                grad_kernel_a, grad_vies_a, grad_kernel_b, grad_vies_b = grads_blocos[b]
                kernels_a[b] += aprendizado * grad_kernel_a
                vieses_a[b] += aprendizado * grad_vies_a
                kernels_b[b] += aprendizado * grad_kernel_b
                vieses_b[b] += aprendizado * grad_vies_b

            peso += aprendizado * grad_peso
            vies += aprendizado * grad_vies

            custo += erro ** 2

        historico_custo.append(custo)

        if n % 20 == 0:
            print("Epoca:{} Custo:{}".format(n, custo))

    print("\nKernel de entrada final:\n", kernel_entrada, "\nPesos finais:", peso, "Bias final:", vies)

PlotarAmostras(amostras_treino[:18], 'Imagens de treino (18 de 80)', 'imagens/resnet/Imagens_treino.png')

ResNet(input)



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
               'imagens/resnet/Imagens_teste.png', predicoes=predicoes_teste)

PlotarBlocoResidual([amostras_teste[0], amostras_teste[2]], 0, 'Dentro do 1º bloco residual',
                    'imagens/resnet/Bloco_residual.png')



epocas_eixo = np.arange(1, len(historico_custo) + 1)

figura, eixo = plt.subplots(figsize=(7, 4.5), layout='constrained')
eixo.plot(epocas_eixo, historico_custo)
eixo.set_xlabel('Época')
eixo.set_ylabel('Custo (escala log)')
eixo.set_title(f'Curva de aprendizado - ResNet ({len(historico_custo)} épocas)')
eixo.set_yscale('log')
eixo.set_xlim(1, len(historico_custo))
eixo.set_xticks([1] + list(range(50, len(historico_custo) + 1, 50)))
eixo.grid(alpha=0.3, which='both')
figura.savefig('imagens/resnet/Curva_perda.png', dpi=150)
plt.close(figura)