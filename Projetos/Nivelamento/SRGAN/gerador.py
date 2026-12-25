"""Gerador de super-resolução. Recebe a imagem degradada e devolve a imagem em 32x32.

baixa (1 x 32/f x 32/f)
  -> Conv 3x3 + ReLU            c
  -> Res x N (resolução baixa)  c
  -> [ Up x2 -> Res ] x log2(f) c        (f = fator: 2 ou 4)
  -> Conv 3x3                   1        correção somada à ampliação bicúbica da entrada

O atalho global faz o gerador começar da ampliação bicúbica e aprender só o
que falta (os contornos), o que estabiliza muito o treino.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from CDCGAN.gerador import BlocoResidual, InicializarPesos


def Degradar(alta, fator, ruido):
    """Cria a imagem de baixa qualidade: reduz a resolução e adiciona ruído gaussiano."""
    baixa = F.avg_pool2d(alta, fator)
    if ruido > 0:
        baixa = baixa + ruido * torch.randn_like(baixa)
    return baixa.clamp(-1, 1)


def Bicubica(baixa, fator):
    """Ampliação bicúbica clássica, usada como referência de comparação."""
    return F.interpolate(baixa, scale_factor=fator, mode='bicubic', align_corners=False).clamp(-1, 1)


class GeradorSR(nn.Module):
    def __init__(self, canais=32, fator=2, blocos=3, norma='batch'):
        super().__init__()
        if fator not in (2, 4):
            raise ValueError("fator deve ser 2 ou 4")
        c = canais
        self.fator = fator

        self.conv_entrada = nn.Conv2d(1, c, 3, padding=1)
        self.ativacao = nn.ReLU()
        self.res_baixa = nn.Sequential(*[BlocoResidual(c, c, inclinacao=0.0, norma=norma) for _ in range(blocos)])

        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.res_alta = nn.ModuleList([BlocoResidual(c, c, inclinacao=0.0, norma=norma)
                                       for _ in range(int(math.log2(fator)))])
        self.conv_saida = nn.Conv2d(c, 1, 3, padding=1)

        InicializarPesos(self)

    def forward(self, baixa):
        """baixa: (N, 1, 32/f, 32/f) em [-1, 1]   ->   (N, 1, 32, 32) em [-1, 1]"""
        h = self.ativacao(self.conv_entrada(baixa))
        h = self.res_baixa(h)
        for res in self.res_alta:
            h = res(self.up(h))
        correcao = self.conv_saida(h)
        return (Bicubica(baixa, self.fator) + correcao).clamp(-1, 1)