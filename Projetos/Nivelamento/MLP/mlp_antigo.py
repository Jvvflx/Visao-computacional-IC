
# W1 = np.random.uniform(low=-1.0, high=1.0, size=(tam_entrada, tam_oculta))
# b1 = np.random.uniform(low=-1.0, high=1.0, size=(1, tam_oculta))

# W2 = np.random.uniform(low=-1.0, high=1.0, size=(tam_oculta, tam_saida))
# b2 = np.random.uniform(low=-1.0, high=1.0, size=(1, tam_saida))

# taxa_aprendizado = 0.5   # epsilon, no artigo
# momentum = 0.9           # alpha, no artigo
# epocas = 5000

# # Velocidades (Δw(n-1)), inicializadas em zero — termo de momento do artigo
# velocidade_W1 = np.zeros_like(W1)
# velocidade_b1 = np.zeros_like(b1)
# velocidade_W2 = np.zeros_like(W2)
# velocidade_b2 = np.zeros_like(b2)

# perdas = []

# # Rastreamento da evolução do gradiente
# norma_grad_W1 = []
# norma_grad_W2 = []
# norma_grad_b1 = []
# norma_grad_b2 = []
# grad_medio_W1 = []
# grad_medio_W2 = []


# print("Treinando a rede MLP (com momentum)...")

# Ciclo de Treinamento
# for epoca in range(epocas):
    
#     # FEEDFORWARD (Propagação para frente)
#     # Camada Oculta
#     input_oculto = np.dot(X, W1) + b1
#     output_oculto = sigmoid(input_oculto)
    
#     # Camada de Saída
#     input_saida = np.dot(output_oculto, W2) + b2
#     output_predicao = sigmoid(input_saida)
    
#     # BACKPROPAGATION (Retropropagação do erro)
#     # Calcular o erro na saída (Alvo - Predição)
#     erro_output = y - output_predicao
    
#     # Gradiente na camada de saída (Erro * Derivada da Ativação)
#     d_output = erro_output * sigmoid_derivative(output_predicao)
    
#     # Calcular a contribuição do erro para a camada oculta em relação aos pesos da camada seguinte
#     erro_oculto = d_output.dot(W2.T)
    
#     # Gradiente na camada oculta
#     d_oculto = erro_oculto * sigmoid_derivative(output_oculto)
    
#     # Gradientes em relação aos pesos (antes de aplicar taxa de aprendizado/momentum)
#     grad_W2 = output_oculto.T.dot(d_output)
#     grad_b2 = np.sum(d_output, axis=0, keepdims=True)
#     grad_W1 = X.T.dot(d_oculto)
#     grad_b1 = np.sum(d_oculto, axis=0, keepdims=True)
    
#     # ATUALIZAÇÃO DOS PESOS E VIESES (Regra Delta com Momento)
#     # Δw(n) = epsilon * gradiente + alpha * Δw(n-1)
#     velocidade_W2 = taxa_aprendizado * grad_W2 + momentum * velocidade_W2
#     velocidade_b2 = taxa_aprendizado * grad_b2 + momentum * velocidade_b2

#     velocidade_W1 = taxa_aprendizado * grad_W1 + momentum * velocidade_W1
#     velocidade_b1 = taxa_aprendizado * grad_b1 + momentum * velocidade_b1

#     W2 += velocidade_W2
#     b2 += velocidade_b2
#     W1 += velocidade_W1
#     b1 += velocidade_b1

#     emq = np.mean(np.square(erro_output))
#     perdas.append(emq)
    
#     if epoca % 100 == 0:
#         # Registrar as normas e a média dos gradientes desta época
#         norma_grad_W1.append(np.linalg.norm(grad_W1))
#         norma_grad_W2.append(np.linalg.norm(grad_W2))
#         norma_grad_b1.append(np.linalg.norm(grad_b1))
#         norma_grad_b2.append(np.linalg.norm(grad_b2))
#         grad_medio_W1.append(np.mean(np.abs(grad_W1)))
#         grad_medio_W2.append(np.mean(np.abs(grad_W2)))
    
#     # Exibir o erro médio quadrado
#     if epoca % 500 == 0:
#         print(f"Época {epoca:5d} -> Erro Quadrático Médio: {emq:.6f} "
#               f"-> ||grad W1||: {norma_grad_W1[-1]:.6f} -> ||grad W2||: {norma_grad_W2[-1]:.6f}")


# print("\nTreinamento concluído!")
# print("\nResultados finais obtidos após as saídas binárias:")
# for i in range(len(X)):
#     resultado = 1 if output_predicao[i][0] > 0.5 else 0
#     print(f"Entrada: {X[i]} -> Saída Real da Rede: {output_predicao[i][0]:.4f} -> Classificação: {resultado}")
