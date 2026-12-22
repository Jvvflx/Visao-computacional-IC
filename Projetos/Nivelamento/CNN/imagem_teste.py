import numpy as np
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

def convolve2d_naive(imagem, kernel):
    
    H, W = imagem.shape
    kh, kw = kernel.shape
    saida = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(saida.shape[0]):
        for j in range(saida.shape[1]):
            janela = imagem[i:i + kh, j:j + kw]
            saida[i, j] = np.sum(janela * kernel)
    return saida

# Imagem sintética 24x24: quadrado + linha diagonal
img = np.zeros((24, 24))
img[5:15, 4:14] = 1.0                     # quadrado
for k in range(10):
    img[12 + k, 12 + k] = 1.0             # diagonal

sobel_vertical = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]])   # detecta bordas verticais

sobel_horizontal = sobel_vertical.T       # detecta bordas horizontais

mapa_v = convolve2d_naive(img, sobel_vertical)
mapa_h = convolve2d_naive(img, sobel_horizontal)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
axs[0].imshow(img, cmap="gray");              axs[0].set_title("Imagem original")
axs[1].imshow(mapa_v, cmap="RdBu"); axs[1].set_title("Filtro: bordas verticais")
axs[2].imshow(mapa_h, cmap="RdBu"); axs[2].set_title("Filtro: bordas horizontais")
for a in axs: a.axis("off")
plt.tight_layout(); 
plt.savefig('imagens/sobel.png')




def convolve2d(imagem, kernel, stride=1, padding=0):
    if padding > 0:
        imagem = np.pad(imagem, padding)
    kh, kw = kernel.shape
    janelas = sliding_window_view(imagem, (kh, kw))[::stride, ::stride]
    return np.einsum("ijmn,mn->ij", janelas, kernel)


def tamanho_saida(H, K, S=1, P=0):
    return (H + 2 * P - K) // S + 1


print(f"{'stride':>6} {'padding':>8} {'saída':>10}   (entrada 24x24, kernel 3x3)")
for s, p in [(1, 0), (1, 1), (2, 0), (2, 1)]:
    out = convolve2d(img, sobel_vertical, stride=s, padding=p)
    assert out.shape[0] == tamanho_saida(24, 3, s, p)
    print(f"{s:>6} {p:>8} {str(out.shape):>10}")


def relu(x):
    return np.maximum(0, x)


def max_pool2d(x, tam=2):
    H, W = x.shape
    H2, W2 = H // tam, W // tam
    blocos = x[:H2 * tam, :W2 * tam].reshape(H2, tam, W2, tam)
    return blocos.max(axis=(1, 3))


ativ = relu(convolve2d(img, sobel_vertical, padding=1))
pool = max_pool2d(ativ, 2)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
axs[0].imshow(convolve2d(img, sobel_vertical, padding=1), cmap="RdBu"); axs[0].set_title("Convolução (valores + e -)")
axs[1].imshow(ativ, cmap="gray");  axs[1].set_title("Após ReLU (só positivos)")
axs[2].imshow(pool, cmap="gray");  axs[2].set_title(f"Após MaxPool 2x2  {ativ.shape} → {pool.shape}")
for a in axs: a.axis("off")
plt.tight_layout();
plt.savefig('imagens/pooling.png')