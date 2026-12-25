"""GAN de super-resolução: o gerador recebe uma imagem degradada de uma das 3 classes
(círculo, quadrado ou triângulo) e devolve a imagem 32x32. Nenhuma das duas redes recebe
o rótulo como entrada (a não ser com --condicional). O discriminador vê só a imagem e dá
1 logit (real ou gerada):

    discriminador   imagem real (HR)         -> alvo 0,9 (label smoothing)
                    imagem do gerador (SR)   -> alvo 0
    gerador         BCE adversária (alvo 1) + peso_pixel · L1(SR, HR) + peso_l2 · L2(SR, HR)
                    L2 = erro quadrático médio entre a imagem gerada e a original

Uso:
    python treino_sr.py                              # padrão: 16x16 -> 32x32
    python treino_sr.py --fator 4 --ruido-lr 0.15    # 8x8 -> 32x32, mais difícil
    python treino_sr.py --epocas 5 --amostras 2000   # teste rápido
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from CDCGAN.dataset_sintetico import gerar_dataset
from CDCGAN.discriminador import Discriminador3Logits
from SRGAN.gerador import GeradorSR, Degradar, Bicubica
from CDCGAN.treino import TreinarClassificador

CLASSES = ("círculo", "quadrado", "triângulo")


# ============================================================
# MÉTRICAS
# ============================================================

def PSNR(imagens, referencia):
    """Relação sinal-ruído de pico, em dB. Valores maiores = mais parecido. Faixa [0, 1]."""
    erro = (((imagens + 1) / 2 - (referencia + 1) / 2) ** 2).flatten(1).mean(dim=1)
    return (10 * torch.log10(1.0 / erro.clamp_min(1e-10))).mean().item()


@torch.no_grad()
def Acerto(classificador, imagens, classes):
    return (classificador(imagens).argmax(dim=1) == classes).float().mean().item()


@torch.no_grad()
def Avaliar(G, classificador, baixa, alta, classes, fator):
    """Compara o gerador com a ampliação bicúbica nas imagens de validação."""
    G.eval()
    sr = torch.cat([G(baixa[i:i + 500]) for i in range(0, len(baixa), 500)])
    G.train()
    bicubica = Bicubica(baixa, fator)
    return {'psnr_g': PSNR(sr, alta), 'psnr_bicubica': PSNR(bicubica, alta),
            'acc_g': Acerto(classificador, sr, classes), 'acc_bicubica': Acerto(classificador, bicubica, classes)}


# ============================================================
# IMAGEM DE COMPARAÇÃO
# ============================================================

def SalvarComparacao(caminho, baixa, bicubica, sr, alta, zoom=3):
    """Uma coluna por amostra; linhas: entrada degradada, bicúbica, gerador, original."""
    def Tile(x):
        pixels = ((x[0].cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        return np.kron(pixels, np.ones((zoom, zoom), dtype=np.uint8))

    margem, lado = 4, 32 * zoom
    n = len(alta)
    grade = np.full((4 * (lado + margem) + margem, n * (lado + margem) + margem), 128, dtype=np.uint8)
    # A entrada degradada é ampliada por repetição de pixels, só para caber na grade
    baixa_exibida = F.interpolate(baixa, size=alta.shape[-2:], mode='nearest')
    for coluna in range(n):
        for linha, fonte in enumerate((baixa_exibida, bicubica, sr, alta)):
            y0, x0 = margem + linha * (lado + margem), margem + coluna * (lado + margem)
            grade[y0:y0 + lado, x0:x0 + lado] = Tile(fonte[coluna])
    Image.fromarray(grade).save(caminho)


# ============================================================
# TREINAMENTO
# ============================================================

def main():
    p = argparse.ArgumentParser(description="Treina a GAN de super-resolução")
    p.add_argument("--epocas", type=int, default=30)
    p.add_argument("--lote", type=int, default=32)
    p.add_argument("--amostras", type=int, default=12_000)
    p.add_argument("--fator", type=int, default=2, choices=[2, 4], help="32/fator = lado da entrada")
    p.add_argument("--ruido-lr", type=float, default=0.1, help="desvio do ruído somado à entrada")
    p.add_argument("--canais", type=int, default=32, help="canais do gerador e do discriminador")
    p.add_argument("--blocos", type=int, default=3, help="blocos residuais do gerador em baixa resolução")
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--peso-adv", type=float, default=1.0, help="peso da perda adversária")
    p.add_argument("--peso-pixel", type=float, default=100.0, help="peso do erro L1; 0 desliga")
    p.add_argument("--peso-l2", type=float, default=100.0, help="peso do erro L2 (MSE) entre SR e HR; 0 desliga")
    p.add_argument("--alvo-real", type=float, default=0.9, help="alvo da classe correta nas reais, no discriminador")
    p.add_argument("--norma", choices=["batch", "instancia"], default="batch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--saida", default="SRGAN/resultados_srgan")
    p.add_argument("--log", type=int, default=50, help="iterações entre logs")
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dispositivo = torch.device(args.dispositivo)
    os.makedirs(args.saida, exist_ok=True)
    print(f"dispositivo: {dispositivo}   entrada {32 // args.fator}x{32 // args.fator} -> saída 32x32")

    print("gerando dataset...")
    x_np, y_np = gerar_dataset(args.amostras, args.seed)
    imagens = torch.from_numpy(x_np).to(dispositivo)
    rotulos = torch.from_numpy(y_np).to(dispositivo)

    # 85% para treinar, 15% para validar (o mesmo corte do classificador de avaliação)
    corte = int(args.amostras * 0.85)
    if args.lote > corte:
        p.error("--lote não pode ser maior que 85% de --amostras")
    classificador, acerto_real = TreinarClassificador(imagens, rotulos, dispositivo)
    classificador.eval()

    # A validação usa sempre o mesmo ruído, para as épocas serem comparáveis
    gerador_ruido = torch.Generator(device=dispositivo).manual_seed(args.seed)
    alta_val, y_val = imagens[corte:], rotulos[corte:]
    baixa_val = F.avg_pool2d(alta_val, args.fator)
    baixa_val = (baixa_val + args.ruido_lr * torch.randn(baixa_val.shape, device=dispositivo,
                                                          generator=gerador_ruido)).clamp(-1, 1)
    classes_val = y_val.argmax(dim=1)

    G = GeradorSR(args.canais, args.fator, args.blocos, args.norma).to(dispositivo)
    D = Discriminador3Logits(args.canais, args.norma).to(dispositivo)
    otim_g = torch.optim.Adam(G.parameters(), lr=args.lr_g, betas=(args.beta1, 0.999))
    otim_d = torch.optim.Adam(D.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()

    print(f"parâmetros: gerador {sum(q.numel() for q in G.parameters()):,}  "
          f"discriminador {sum(q.numel() for q in D.parameters()):,}".replace(",", "."))

    # 4 imagens de validação por classe para a grade de comparação
    indices_fixos = torch.cat([torch.nonzero(classes_val == k)[:4, 0] for k in range(3)])

    hist = {nome: [] for nome in ('dis', 'ger', 'pixel', 'l2', 'd_real', 'd_falso')}
    hist_epoca = {nome: [] for nome in ('psnr_g', 'psnr_bicubica', 'acc_g', 'acc_bicubica')}

    base = Avaliar(G, classificador, baixa_val, alta_val, classes_val, args.fator)
    print(f"referência: PSNR bicúbica {base['psnr_bicubica']:.2f} dB  |  gerador no início {base['psnr_g']:.2f} dB  |  "
          f"acerto do classificador: bicúbica {base['acc_bicubica']:.1%}, imagens reais {acerto_real:.1%}")

    iteracoes = corte // args.lote
    for epoca in range(1, args.epocas + 1):
        ordem = torch.randperm(corte, device=dispositivo)
        inicio = time.time()

        for it in range(iteracoes):
            indices = ordem[it * args.lote:(it + 1) * args.lote]
            alta, y = imagens[indices], rotulos[indices]
            baixa = Degradar(alta, args.fator, args.ruido_lr)

            # Passo 1: treina só D. O gerador roda sem gradiente.
            with torch.no_grad():
                sr = G(baixa)
            # 3 logits por imagem: real (HR) -> 0,9 só na classe de y   gerada (SR) -> [0, 0, 0]
            alvo_classe = y.float()
            logits_real = D(alta)
            logits_falso = D(sr)
            perda_d = bce(logits_real, args.alvo_real * alvo_classe) \
                + bce(logits_falso, torch.zeros_like(logits_falso))
            otim_d.zero_grad()
            perda_d.backward()
            otim_d.step()

            # Passo 2: treina só G, enganando D e aproximando a imagem original.
            sr = G(baixa)
            logits = D(sr)
            # G quer que SR passe por uma imagem real da classe correta
            perda_adv = bce(logits, alvo_classe)
            perda_pixel = F.l1_loss(sr, alta)    # erro absoluto médio SR x HR
            perda_l2 = F.mse_loss(sr, alta)      # erro quadrático médio SR x HR
            perda_g = args.peso_adv * perda_adv + args.peso_pixel * perda_pixel + args.peso_l2 * perda_l2
            otim_g.zero_grad()
            perda_g.backward()
            otim_g.step()

            hist['dis'].append(perda_d.item())
            hist['ger'].append(perda_adv.item())
            hist['pixel'].append(perda_pixel.item())
            hist['l2'].append(perda_l2.item())
            # D(x) e D(G): probabilidade que D dá a "real da classe correta", nas reais e nas geradas
            hist['d_real'].append((torch.sigmoid(logits_real) * alvo_classe).sum(dim=1).mean().item())
            hist['d_falso'].append((torch.sigmoid(logits_falso) * alvo_classe).sum(dim=1).mean().item())

            if (it + 1) % args.log == 0 or it + 1 == iteracoes:
                print(f"época {epoca} it {it + 1}/{iteracoes} L_D={perda_d.item():.3f} L_adv={perda_adv.item():.3f} "
                      f"L1={perda_pixel.item():.4f} L2={perda_l2.item():.5f} "
                      f"D(x)={hist['d_real'][-1]:.3f} D(G)={hist['d_falso'][-1]:.3f} "
                      f"[{time.time() - inicio:.0f}s]", flush=True)

        m = Avaliar(G, classificador, baixa_val, alta_val, classes_val, args.fator)
        for nome in hist_epoca:
            hist_epoca[nome].append(m[nome])
        print(f"==> época {epoca}: PSNR gerador {m['psnr_g']:.2f} dB (bicúbica {m['psnr_bicubica']:.2f})  |  "
              f"classe reconhecida: gerador {m['acc_g']:.1%} (bicúbica {m['acc_bicubica']:.1%}, reais {acerto_real:.1%})",
              flush=True)

        with torch.no_grad():
            G.eval()
            baixa_f = baixa_val[indices_fixos]
            sr_f = G(baixa_f)
            G.train()
        SalvarComparacao(os.path.join(args.saida, f"epoca_{epoca:03d}.png"), baixa_f,
                         Bicubica(baixa_f, args.fator), sr_f, alta_val[indices_fixos])

        torch.save({'G': G.state_dict(), 'D': D.state_dict(), 'args': vars(args), 'modo': 'super_resolucao'},
                   os.path.join(args.saida, "checkpoint.pt"))
        np.savez(os.path.join(args.saida, "historico.npz"), acerto_classificador=acerto_real,
                 **hist, **{nome: np.array(v) for nome, v in hist_epoca.items()})


if __name__ == "__main__":
    main()