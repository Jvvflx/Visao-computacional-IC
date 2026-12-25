"""Discriminador com 1 logit (real ou gerada), com condicionamento opcional.

imagem (1x32x32)                 <- + 3 mapas do rótulo, só se condicional=True
  -> Conv1 3x3 + LeakyReLU    c x 32 x 32      (sem normalização)
  -> Res 1 (stride 1)         c x 32 x 32
  -> Res 2 (stride 2)        2c x 16 x 16
  -> Res 3 (stride 2)        4c x 8 x 8
  -> Densa (4c*8*8 -> 1)     1 logit, sem ativação

O logit responde: "isto é uma imagem REAL?" (a sigmoide está embutida no
BCEWithLogitsLoss). Interpretação da saída:
    real  -> logit alto
    falsa -> logit baixo
"""

import torch
import torch.nn as nn

from CDCGAN.gerador import BlocoResidual, InicializarPesos, NUM_CLASSES


class Discriminador1Logit(nn.Module):
    def __init__(self, canais=64, norma='batch', condicional=False):
        super().__init__()
        c = canais
        self.condicional = condicional
        canais_entrada = 1 + NUM_CLASSES if condicional else 1

        self.conv1 = nn.Conv2d(canais_entrada, c, 3, padding=1)
        self.ativacao = nn.LeakyReLU(0.2)
        self.res1 = BlocoResidual(c, c, stride=1, norma=norma)
        self.res2 = BlocoResidual(c, 2 * c, stride=2, norma=norma)
        self.res3 = BlocoResidual(2 * c, 4 * c, stride=2, norma=norma)
        self.densa = nn.Linear(4 * c * 8 * 8, 1)

        InicializarPesos(self)

    def forward(self, imagem, y=None):
        """imagem: (N, 1, 32, 32)   y: (N, 3) one-hot   ->   logits (N, 1)

        y é ignorado quando o discriminador não é condicional.
        """
        if self.condicional:
            if y is None:
                raise ValueError("o discriminador condicional precisa do rótulo y")
            # cada posição do one-hot vira um mapa constante 32x32
            mapas = y.to(imagem.dtype)[:, :, None, None].expand(-1, -1, *imagem.shape[-2:])
            imagem = torch.cat([imagem, mapas], dim=1)

        h = self.ativacao(self.conv1(imagem))
        h = self.res3(self.res2(self.res1(h)))
        return self.densa(h.flatten(1))


class Discriminador3Logits(nn.Module):
    """Discriminador com 3 logits, um por classe (mesma espinha do de 1 logit).

    O rótulo NÃO entra na imagem; ele é usado apenas para montar o alvo.
    O logit k responde: "isto é uma imagem REAL da classe k?"

    Alvos para o BCEWithLogitsLoss, com y em one-hot (N, 3):
        D, imagem real de rótulo y  -> y         (ex.: [0, 1, 0])
        D, imagem falsa             -> zeros     ([0, 0, 0])
        G, imagem falsa de rótulo y -> y         (quer passar por real da classe y)
    """

    def __init__(self, canais=64, norma='batch'):
        super().__init__()
        c = canais

        self.conv1 = nn.Conv2d(1, c, 3, padding=1)
        self.ativacao = nn.LeakyReLU(0.2)
        self.res1 = BlocoResidual(c, c, stride=1, norma=norma)
        self.res2 = BlocoResidual(c, 2 * c, stride=2, norma=norma)
        self.res3 = BlocoResidual(2 * c, 4 * c, stride=2, norma=norma)
        self.densa = nn.Linear(4 * c * 8 * 8, NUM_CLASSES)

        InicializarPesos(self)

    def forward(self, imagem):
        """imagem: (N, 1, 32, 32)   ->   logits (N, 3), sem ativação"""
        h = self.ativacao(self.conv1(imagem))
        h = self.res3(self.res2(self.res1(h)))
        return self.densa(h.flatten(1))