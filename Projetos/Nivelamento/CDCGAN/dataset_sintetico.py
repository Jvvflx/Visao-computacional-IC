"""Dataset sintético para a CDCGAN: círculos, quadrados e triângulos 32x32.

Cada amostra é um par (x, y):
    x -> imagem float32, formato 1x32x32, valores em [-1, 1]
    y -> rótulo one-hot float32 com 3 posições

Uso:
    python dataset_sintetico.py
    python dataset_sintetico.py --amostras 30000 --seed 7

Dependências: numpy e pillow (torch apenas para o treinamento).
"""

import argparse

import numpy as np
from PIL import Image, ImageDraw

# ============================================================
# CONFIGURAÇÃO
# ============================================================

CLASSES = ("circulo", "quadrado", "triangulo")  # índices 0, 1 e 2
TAMANHO = 32             # lado da imagem final, em pixels
ESCALA = 4               # desenha 4x maior e reduz, para suavizar as bordas
RAIO_MIN, RAIO_MAX = 6.0, 12.0  # raio do círculo que envolve a forma


# ============================================================
# GERAÇÃO DAS IMAGENS
# ============================================================

def desenhar_forma(classe: int, rng: np.random.Generator) -> np.ndarray:
    """Desenha uma forma branca em fundo preto. Retorna uint8 32x32."""
    raio = rng.uniform(RAIO_MIN, RAIO_MAX)
    # O centro é limitado para a forma nunca sair da imagem
    cx, cy = rng.uniform(raio, TAMANHO - raio, size=2)
    rotacao = rng.uniform(0, 2 * np.pi)

    lado = TAMANHO * ESCALA
    imagem = Image.new("L", (lado, lado), color=0)
    desenho = ImageDraw.Draw(imagem)
    r, x, y = raio * ESCALA, cx * ESCALA, cy * ESCALA

    if CLASSES[classe] == "circulo":
        # A rotação não altera um círculo
        desenho.ellipse([x - r, y - r, x + r, y + r], fill=255)
    else:
        n_vertices = 4 if CLASSES[classe] == "quadrado" else 3
        angulos = rotacao + np.arange(n_vertices) * 2 * np.pi / n_vertices
        vertices = [(float(x + r * np.cos(a)), float(y + r * np.sin(a)))
                    for a in angulos]
        desenho.polygon(vertices, fill=255)

    imagem = imagem.resize((TAMANHO, TAMANHO), Image.Resampling.LANCZOS)
    return np.asarray(imagem, dtype=np.uint8)


# ============================================================
# PRÉ-PROCESSAMENTO
# ============================================================

def normalizar(imagens: np.ndarray) -> np.ndarray:
    """[0, 255] -> [-1, 1], a mesma faixa da saída tanh do gerador."""
    return imagens.astype(np.float32) / 127.5 - 1.0


def one_hot(rotulos: np.ndarray) -> np.ndarray:
    """Índices (N,) -> matriz one-hot (N, 3)."""
    return np.eye(len(CLASSES), dtype=np.float32)[rotulos]


def gerar_dataset(n_amostras: int = 12_000, seed: int = 42):
    """Gera o dataset com classes balanceadas e reprodutível pela seed.

    Retorna:
        x: (N, 1, 32, 32) float32 em [-1, 1]
        y: (N, 3) float32 em one-hot
    """
    if n_amostras <= 0:
        raise ValueError("n_amostras deve ser maior que zero")

    rng = np.random.default_rng(seed)

    # 0,1,2,0,1,2,... embaralhado: diferença máxima de 1 entre as classes
    rotulos = np.arange(n_amostras) % len(CLASSES)
    rng.shuffle(rotulos)

    imagens = np.stack([desenhar_forma(int(c), rng) for c in rotulos])
    x = normalizar(imagens)[:, None, :, :]  # adiciona o canal
    return x, one_hot(rotulos)


# ============================================================
# INTEGRAÇÃO COM PYTORCH
# ============================================================

def criar_dataloader(n_amostras: int = 12_000, batch_size: int = 64,
                     seed: int = 42):
    """DataLoader que entrega lotes (x, y) para o treinamento."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    x, y = gerar_dataset(n_amostras, seed)
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    gerador_aleatorio = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      drop_last=True, generator=gerador_aleatorio)


# ============================================================
# VISUALIZAÇÃO
# ============================================================

def salvar_amostras(x: np.ndarray, y: np.ndarray, caminho: str,
                    por_classe: int = 8, zoom: int = 4) -> None:
    """Salva uma grade PNG: uma linha por classe."""
    celula, margem = TAMANHO * zoom, 4
    passo = celula + margem
    grade = Image.new("L", (por_classe * passo + margem,
                            len(CLASSES) * passo + margem), color=128)
    rotulos = y.argmax(axis=1)

    for linha in range(len(CLASSES)):
        indices = np.flatnonzero(rotulos == linha)[:por_classe]
        for coluna, i in enumerate(indices):
            pixels = np.rint((x[i, 0] + 1.0) * 127.5).astype(np.uint8)
            img = Image.fromarray(pixels).resize((celula, celula),
                                                 Image.Resampling.NEAREST)
            grade.paste(img, (margem + coluna * passo, margem + linha * passo))

    grade.save(caminho)


# ============================================================
# EXECUÇÃO
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o dataset sintético")
    parser.add_argument("--amostras", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--saida", default="dataset_formas.npz")
    parser.add_argument("--previa", default="amostras.png")
    args = parser.parse_args()

    x, y = gerar_dataset(args.amostras, args.seed)
    np.savez_compressed(args.saida, x=x, y=y, classes=np.array(CLASSES))
    salvar_amostras(x, y, args.previa)

    contagem = y.sum(axis=0).astype(int)
    print(f"x: {x.shape} {x.dtype} faixa [{x.min():.2f}, {x.max():.2f}]")
    print(f"y: {y.shape} {y.dtype}")
    print("por classe:", dict(zip(CLASSES, contagem.tolist())))
    print(f"salvo em {args.saida} e {args.previa}")


if __name__ == "__main__":
    main()