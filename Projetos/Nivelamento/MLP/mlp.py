import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sem janela: só salva arquivos
import matplotlib.pyplot as plt

class MLP():
    def __init__(self, tam_camadas, funcao, funcao_derivada, momentum_ativo=0,
                 taxa_aprendizado=0.5, momentum=0.5, variacao_peso=0.5,
                 funcao_saida=None, funcao_saida_derivada=None,
                 inicializacao="uniforme", vies_inicial=None):
        
        self.tam_camadas = tam_camadas
        self.qtd_camadas = len(tam_camadas) - 1
        self.taxa_aprendizado = taxa_aprendizado
        self.momentum_ativo = momentum_ativo
        
        self.funcao = funcao
        self.funcao_derivada = funcao_derivada
        # Camada de saída pode ter ativação própria (padrão: a mesma das ocultas)
        self.funcao_saida = funcao_saida or funcao
        self.funcao_saida_derivada = funcao_saida_derivada or funcao_derivada
        self.momentum = momentum
        self._cache = []
        
        self.pesos = []
        self.vieses = []
        self.velocidade_pesos = []
        self.velocidade_vieses = []

        # Históricos armazenados durante o treinamento (usados nos gráficos)
        self.hist_perdas = []
        self.hist_norma_grad = [[] for _ in range(self.qtd_camadas)]   # ||∇W|| por camada
        self.hist_grad_medio = [[] for _ in range(self.qtd_camadas)]   # média |∇W| por camada
        
        for i in range(self.qtd_camadas):
            n_in, n_out = tam_camadas[i], tam_camadas[i + 1]
            if inicializacao == "he":
                # He: variância 2/n_in, adequada para ReLU
                w = np.random.randn(n_out, n_in) * 2 / n_in
            else:
                w = np.random.uniform(-variacao_peso, variacao_peso, size=(n_out, n_in))

            if vies_inicial is not None:
                # viés levemente positivo evita neurônios ReLU "mortos" no início
                v = np.full((n_out, 1), float(vies_inicial))
            else:
                v = np.random.uniform(-variacao_peso, variacao_peso, size=(n_out, 1))
            
            self.pesos.append(w)
            self.vieses.append(v)
            self.velocidade_pesos.append(np.zeros_like(w))
            self.velocidade_vieses.append(np.zeros_like(v))

    
    def foward(self, X):
        
        ativacoes = [X]
        entrada = X
        
        for i in range(self.qtd_camadas):   
            
            x_camada = self.pesos[i] @ entrada + self.vieses[i]     
            f = self.funcao_saida if i == self.qtd_camadas - 1 else self.funcao
            y_camada = f(x_camada)
            ativacoes.append(y_camada)
            entrada = y_camada  
            
        self._cache = ativacoes
        return ativacoes[-1]
    
    
    def backpropagation(self, y_alvo):
        
        ativacoes = self._cache
        y_predito = ativacoes[-1]
        
        delta = (y_alvo - y_predito) * self.funcao_saida_derivada(y_predito)
        
        grad_w = [None] * self.qtd_camadas
        grad_v = [None] * self.qtd_camadas
        
        for l in reversed(range(self.qtd_camadas)):
            
            y_previo = ativacoes[l]
            
            grad_w[l] = delta @ y_previo.T
            grad_v[l] = np.sum(delta, axis=1, keepdims=True)
            
            if l > 0:
                y_l = ativacoes[l]
                
                delta = (self.pesos[l].T @ delta) * self.funcao_derivada(y_l)
            
        for l in range(self.qtd_camadas):
            
            self.velocidade_pesos[l] = self.taxa_aprendizado * grad_w[l] + (self.momentum_ativo * self.momentum * self.velocidade_pesos[l])
            self.velocidade_vieses[l] = self.taxa_aprendizado * grad_v[l] + (self.momentum_ativo * self.momentum * self.velocidade_vieses[l])
            
            self.pesos[l] += self.velocidade_pesos[l]
            self.vieses[l] += self.velocidade_vieses[l]
            
            # Armazena a evolução do gradiente desta época
            self.hist_norma_grad[l].append(np.linalg.norm(grad_w[l]))
            self.hist_grad_medio[l].append(np.mean(np.abs(grad_w[l])))

    def treinamento(self, X, y, epocas = 5000, verbose = 500):
        
        for epoca in range(1, epocas + 1):
            y_hat = self.foward(X)
            perda = emq(y,y_hat)
            self.hist_perdas.append(perda)
            self.backpropagation(y)
            
            if verbose and epoca % verbose == 0:
                print(f'Época {epoca} | Soma dos erros quadráticos: {perda}')
        
        return self.hist_perdas
    
    def predicao(self, X):
        return self.foward(X)
        

# Funções de Ativação (Sigmoide Logística e sua derivada)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

def relu(x):
    return np.maximum(0, x)
    
def relu_derivative(x):
    return (x > 0).astype(float)

def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2


# Funções de erro
def emq(y_alvo, y_hat):
    return 0.5 * np.sum((y_alvo - y_hat) ** 2)


def plotar_resultados(rede, X, y, diretorio="imagens", titulo_problema="XOR"):
    """
    Gera os gráficos a partir dos valores armazenados na rede e salva em `diretorio`:
      - curva_erro.png
      - gradientes.png
      - fronteira_decisao.png  (apenas para entradas com 2 atributos)
    Retorna a lista de caminhos salvos.
    """
    os.makedirs(diretorio, exist_ok=True)
    caminhos = []

    # 1) Curva de erro
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rede.hist_perdas)
    ax.set_xlabel("Época")
    ax.set_ylabel("E (soma dos erros quadráticos)")
    ax.set_title(f"Convergência da regra delta generalizada ({titulo_problema})")
    ax.grid(True)
    fig.tight_layout()
    caminho = os.path.join(diretorio, "curva_erro.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    caminhos.append(caminho)

    # 2) Evolução do gradiente por camada
    fig, axs = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    for l in range(rede.qtd_camadas):
        rotulo = f"Camada {l + 1}" + (" (saída)" if l == rede.qtd_camadas - 1 else "")
        axs[0].plot(rede.hist_norma_grad[l], label=f"||∇W{l + 1}|| - {rotulo}")
        axs[1].plot(rede.hist_grad_medio[l], label=f"Média |∇W{l + 1}| - {rotulo}")

    axs[0].set_yscale("log")
    axs[0].set_ylabel("Norma do gradiente (log)")
    axs[0].set_title("Evolução da magnitude do gradiente por camada")
    axs[0].legend(fontsize=8)
    axs[0].grid(True, which="both", alpha=0.3)

    axs[1].set_xlabel("Época")
    axs[1].set_ylabel("Gradiente médio absoluto")
    axs[1].set_title("Gradiente médio por camada (escala linear)")
    axs[1].legend(fontsize=8)
    axs[1].grid(True, alpha=0.3)

    fig.tight_layout()
    caminho = os.path.join(diretorio, "gradientes.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    caminhos.append(caminho)

    # 3) Fronteira de decisão (X tem formato (atributos, amostras))
    if X.shape[0] == 2:
        xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
        grade = np.vstack([xx.ravel(), yy.ravel()])        # (2, n_pontos)
        Z = rede.predicao(grade).reshape(xx.shape)

        fig, ax = plt.subplots(figsize=(6, 5))
        cs = ax.contourf(xx, yy, Z, levels=50, cmap="RdBu", alpha=0.7)
        fig.colorbar(cs, ax=ax, label="Saída da rede (y)")
        ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)
        ax.scatter(X[0], X[1], c=np.ravel(y), cmap="RdBu", edgecolors="k", s=150)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title(f"Fronteira de decisão aprendida pela rede ({titulo_problema})")
        fig.tight_layout()
        caminho = os.path.join(diretorio, "fronteira_decisao.png")
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        caminhos.append(caminho)

    print("Imagens salvas em:", *caminhos, sep="\n  ")
    return caminhos

if __name__ == "__main__":
    X = np.array([[0,0,1,1],
                [0,1,0,1]])

    y = np.array([[0,1,1,0]])

    np.random.seed(42)
    
    # Sigmoid nas ocultas e na saída, init uniforme, 2 neurônios ocultos, momentum inativo
    rede1 = MLP([2, 2, 1], sigmoid, sigmoid_derivative)
    rede1.treinamento(X, y)
    print(np.round(rede1.predicao(X), 3))

    plotar_resultados(rede1, X, y, diretorio="imagens/sigmoid_1")
    
    # Sigmoid nas ocultas e na saída, init uniforme, 2 neurônios ocultos, momentum ativo
    rede2 = MLP([2, 2, 1], sigmoid, sigmoid_derivative, momentum_ativo=1)
    rede2.treinamento(X, y)
    print(np.round(rede2.predicao(X), 3))

    plotar_resultados(rede2, X, y, diretorio="imagens/sigmoid_2")
    
    
    # Tanh nas ocultas e na saída, init uniforme, 2 neurônios ocultos
    rede3 = MLP([2, 2, 1], tanh, tanh_derivative, taxa_aprendizado=0.1)
    rede3.treinamento(X, y)
    print(np.round(rede3.predicao(X), 3))

    plotar_resultados(rede3, X, y, diretorio="imagens/tanh")
    
    # ReLU nas ocultas, sigmoide na saída, init He, viés inicial positivo, 2 neurônios ocultos
    rede4 = MLP([2, 2, 1], relu, relu_derivative, taxa_aprendizado=0.1,
                funcao_saida=sigmoid, funcao_saida_derivada=sigmoid_derivative,
                inicializacao="he", vies_inicial=0.1)
    rede4.treinamento(X, y)
    print(np.round(rede4.predicao(X), 3))

    plotar_resultados(rede4, X, y, diretorio="imagens/relu1")
    
    # ReLU nas ocultas, sigmoide na saída, init He, viés inicial positivo, 8 neurônios ocultos
    rede5 = MLP([2, 8, 1], relu, relu_derivative, taxa_aprendizado=0.1,
                funcao_saida=sigmoid, funcao_saida_derivada=sigmoid_derivative,
                inicializacao="he", vies_inicial=0.1)
    rede5.treinamento(X, y)
    print(np.round(rede5.predicao(X), 3))

    plotar_resultados(rede5, X, y, diretorio="imagens/relu2")
    
    