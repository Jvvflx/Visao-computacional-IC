"""Treinamento da CDCGAN em PyTorch, com atualização alternada.

Os valores padrão são os recomendados para esta rede. Para a arquitetura
exata da apresentação:
    python treino_torch.py --canais 64 --dim-ruido 100

Exemplos:
    python treino_torch.py                              # padrão recomendado
    python treino_torch.py --epocas 5 --amostras 2000   # teste rápido
    python treino_torch.py --rotulo-mapas --embedding 16
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from CDCGAN.dataset_sintetico import gerar_dataset, salvar_amostras
from CDCGAN.discriminador import Discriminador1Logit
from CDCGAN.gerador import Gerador, NUM_CLASSES



class Classificador(nn.Module):
    """CNN pequena treinada nos dados reais. Serve só para medir a fidelidade."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.densa = nn.Linear(32 * 8 * 8, NUM_CLASSES)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.densa(x.flatten(1))


def TreinarClassificador(imagens, rotulos, dispositivo):
    classes = rotulos.argmax(dim=1)
    corte = int(len(imagens) * 0.85)
    modelo = Classificador().to(dispositivo)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)

    for _ in range(3):
        ordem = torch.randperm(corte, device=dispositivo)
        for inicio in range(0, corte, 128):
            lote = ordem[inicio:inicio + 128]
            perda = F.cross_entropy(modelo(imagens[lote]), classes[lote])
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()

    with torch.no_grad():
        acerto = (modelo(imagens[corte:]).argmax(dim=1) == classes[corte:]).float().mean().item()
    print(f"classificador de avaliação: {acerto:.1%} de acerto em imagens reais separadas")
    return modelo, acerto


@torch.no_grad()
def Fidelidade(G, classificador, dim_ruido, dispositivo, por_classe=100):
    """Fração das imagens geradas que o classificador reconhece como a classe pedida."""
    y = torch.eye(NUM_CLASSES, device=dispositivo).repeat_interleave(por_classe, dim=0)
    z = torch.randn(len(y), dim_ruido, device=dispositivo)
    previsto = classificador(G(z, y)).argmax(dim=1)
    return (previsto == y.argmax(dim=1)).float().mean().item()


def main():
    p = argparse.ArgumentParser(description="Treina a CDCGAN em PyTorch")
    p.add_argument("--epocas", type=int, default=40)
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--amostras", type=int, default=12_000)
    p.add_argument("--canais", type=int, default=32, help="64 = apresentação")
    p.add_argument("--dim-ruido", type=int, default=64, help="100 = apresentação")
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--alvo-real", type=float, default=0.9,
                   help="alvo das imagens reais (0,9 = suavização do rótulo; 1,0 = sem)")
    p.add_argument("--embedding", type=int, default=0, help="0 = one-hot direto na densa")
    p.add_argument("--rotulo-mapas", action="store_true", help="também injeta o rótulo como mapas 8x8")
    p.add_argument("--norma", choices=["batch", "instancia"], default="batch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--saida", default="CDCGAN/resultados_cdcgan")
    p.add_argument("--log", type=int, default=50, help="iterações entre logs")
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.lote > args.amostras:
        p.error("--lote não pode ser maior que --amostras")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dispositivo = torch.device(args.dispositivo)
    os.makedirs(args.saida, exist_ok=True)
    print(f"dispositivo: {dispositivo}")


    print("gerando dataset...")
    x_np, y_np = gerar_dataset(args.amostras, args.seed)
    imagens = torch.from_numpy(x_np).to(dispositivo)
    rotulos = torch.from_numpy(y_np).to(dispositivo)

    classificador, acerto_classificador = TreinarClassificador(imagens, rotulos, dispositivo)

    G = Gerador(args.canais, args.dim_ruido, args.embedding, args.rotulo_mapas, args.norma).to(dispositivo)
    D = Discriminador1Logit(args.canais, args.norma).to(dispositivo)
    otim_g = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(args.beta1, 0.999))
    otim_d = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()  # a sigmoide está embutida na perda

    n_g = sum(p.numel() for p in G.parameters())
    n_d = sum(p.numel() for p in D.parameters())
    print(f"parâmetros: gerador {n_g:,}  discriminador {n_d:,}".replace(",", "."))

    # z e rótulos fixos para comparar a evolução: 8 amostras por classe
    z_fixo = torch.randn(8, args.dim_ruido, device=dispositivo).repeat(NUM_CLASSES, 1)
    y_fixo = torch.eye(NUM_CLASSES, device=dispositivo).repeat_interleave(8, dim=0)

    historico_d, historico_g = [], []
    historico_real, historico_falso = [], []   # D(x) e D(G(z)) médios de cada iteração
    historico_fidelidade = []                  # uma medida por época
    iteracoes = args.amostras // args.lote

    for epoca in range(1, args.epocas + 1):
        ordem = torch.randperm(args.amostras, device=dispositivo)
        inicio = time.time()

        for it in range(iteracoes):
            indices = ordem[it * args.lote:(it + 1) * args.lote]
            x, y = imagens[indices], rotulos[indices]
            n = len(indices)

            # Passo 1: treina só D. G roda sem gradiente.
            with torch.no_grad():
                falsas = G(torch.randn(n, args.dim_ruido, device=dispositivo), y)
            logits_real = D(x, y)
            logits_falso = D(falsas, y)
            perda_d = bce(logits_real, torch.full_like(logits_real, args.alvo_real)) \
                + bce(logits_falso, torch.zeros_like(logits_falso))
            otim_d.zero_grad()
            perda_d.backward()
            otim_d.step()

            # Passo 2: treina só G. O gradiente atravessa D, mas só otim_g atualiza.
            y_g = torch.eye(NUM_CLASSES, device=dispositivo)[torch.randint(NUM_CLASSES, (n,), device=dispositivo)]
            falsas = G(torch.randn(n, args.dim_ruido, device=dispositivo), y_g)
            logits = D(falsas, y_g)
            perda_g = bce(logits, torch.ones_like(logits))  # alvo 1: G quer enganar D
            otim_g.zero_grad()
            perda_g.backward()
            otim_g.step()

            historico_d.append(perda_d.item())
            historico_g.append(perda_g.item())
            historico_real.append(torch.sigmoid(logits_real).mean().item())
            historico_falso.append(torch.sigmoid(logits_falso).mean().item())

            if (it + 1) % args.log == 0 or it + 1 == iteracoes:
                print(f"época {epoca} it {it + 1}/{iteracoes} "
                      f"L_D={perda_d.item():.3f} L_G={perda_g.item():.3f} "
                      f"D(x)={torch.sigmoid(logits_real).mean().item():.3f} "
                      f"D(G(z))={torch.sigmoid(logits_falso).mean().item():.3f} "
                      f"[{time.time() - inicio:.0f}s]", flush=True)

        fidelidade = Fidelidade(G, classificador, args.dim_ruido, dispositivo)
        historico_fidelidade.append(fidelidade)
        print(f"==> época {epoca}: fidelidade ao rótulo = {fidelidade:.1%} (acaso = 33%)", flush=True)

        with torch.no_grad():
            grade = G(z_fixo, y_fixo).cpu().numpy()
        salvar_amostras(grade, y_fixo.cpu().numpy(), os.path.join(args.saida, f"epoca_{epoca:03d}.png"))

        torch.save({'G': G.state_dict(), 'D': D.state_dict(), 'args': vars(args)},
                   os.path.join(args.saida, "checkpoint.pt"))
        np.savez(os.path.join(args.saida, "historico.npz"), dis=historico_d, ger=historico_g,
                 d_real=historico_real, d_falso=historico_falso, fidelidade=historico_fidelidade,
                 acerto_classificador=acerto_classificador)


if __name__ == "__main__":
    main()