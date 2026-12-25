"""Gerador condicional da CDCGAN em PyTorch (mesma arquitetura dos arquivos NumPy).

z (dim_ruido) + y (3)
  -> Densa             4c x 8 x 8    (+ Norma + ReLU)
  -> Up 1 (x2)         4c x 16 x 16
  -> Res 1             2c x 16 x 16
  -> Up 2 (x2)         2c x 32 x 32
  -> Res 2              c x 32 x 32
  -> Res 3              c x 32 x 32
  -> Conv 3x3 + tanh    1 x 32 x 32

Com canais (c) = 64 e dim_ruido = 100.
"""

import torch
import torch.nn as nn

NUM_CLASSES = 3


def Norma(canais, tipo):
    # 'batch': BatchNorm de verdade, com estatísticas do lote
    # 'instancia': normaliza cada imagem sozinha, como nos arquivos NumPy
    if tipo == 'batch':
        return nn.BatchNorm2d(canais)
    return nn.InstanceNorm2d(canais, affine=False)


class BlocoResidual(nn.Module):
    """conv -> norma -> ativação -> conv -> norma -> (+ atalho) -> ativação

    O stride vale para a primeira convolução e para o atalho. O atalho é a
    identidade quando o formato não muda; caso contrário, uma conv 1x1.
    """

    def __init__(self, canais_entrada, canais_saida, stride=1, inclinacao=0.2, norma='batch'):
        super().__init__()
        self.conv_a = nn.Conv2d(canais_entrada, canais_saida, 3, stride=stride, padding=1)
        self.norma_a = Norma(canais_saida, norma)
        self.conv_b = nn.Conv2d(canais_saida, canais_saida, 3, padding=1)
        self.norma_b = Norma(canais_saida, norma)
        self.ativacao = nn.LeakyReLU(inclinacao)  # inclinacao = 0 equivale à ReLU

        self.atalho = None
        if stride != 1 or canais_entrada != canais_saida:
            self.atalho = nn.Conv2d(canais_entrada, canais_saida, 1, stride=stride)

    def forward(self, x):
        f = self.ativacao(self.norma_a(self.conv_a(x)))
        f = self.norma_b(self.conv_b(f))
        atalho = x if self.atalho is None else self.atalho(x)
        return self.ativacao(f + atalho)


def InicializarPesos(modulo):
    # Inicialização da DCGAN: N(0; 0,02) nos pesos, 1 +- 0,02 na escala da normalização
    for m in modulo.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.zeros_(m.bias)


class Gerador(nn.Module):
    def __init__(self, canais=64, dim_ruido=100, embedding=0, rotulo_mapas=False, norma='batch'):
        """
        embedding:    0 = concatena o one-hot (3) ao ruído
                      N > 0 = projeta o rótulo para N valores antes de concatenar.
        rotulo_mapas: True = também concatena o rótulo como 3 mapas 8x8 depois da densa.
        """
        super().__init__()
        c = canais
        self.dim_ruido = dim_ruido
        self.canais_densa = 4 * c
        self.rotulo_mapas = rotulo_mapas

        self.embedding = nn.Linear(NUM_CLASSES, embedding, bias=False) if embedding > 0 else None
        dim_rotulo = embedding if embedding > 0 else NUM_CLASSES

        # Densa: (dim_ruido + rótulo) -> 4c * 8 * 8 neurônios
        self.densa = nn.Linear(dim_ruido + dim_rotulo, self.canais_densa * 8 * 8)
        self.norma_densa = Norma(self.canais_densa, norma)
        self.ativacao = nn.ReLU()

        extra = NUM_CLASSES if rotulo_mapas else 0

        # up1 -> res1 -> up2 -> res2 -> res3
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')   # 8x8   -> 16x16
        self.res1 = BlocoResidual(4 * c + extra, 2 * c, inclinacao=0.0, norma=norma)
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')   # 16x16 -> 32x32
        self.res2 = BlocoResidual(2 * c, c, inclinacao=0.0, norma=norma)
        self.res3 = BlocoResidual(c, c, inclinacao=0.0, norma=norma)

        self.conv_saida = nn.Conv2d(c, 1, 3, padding=1)

        InicializarPesos(self)

    def forward(self, z, y):
        """z: (N, dim_ruido)   y: (N, 3) one-hot   ->   imagem (N, 1, 32, 32) em [-1, 1]"""
        rotulo = y if self.embedding is None else self.embedding(y)

        h = self.densa(torch.cat([z, rotulo], dim=1))
        h = h.view(-1, self.canais_densa, 8, 8)
        h = self.ativacao(self.norma_densa(h))

        if self.rotulo_mapas:
            mapas = y[:, :, None, None].expand(-1, -1, 8, 8)
            h = torch.cat([h, mapas], dim=1)

        h = self.up1(h)    # 16x16
        h = self.res1(h)
        h = self.up2(h)    # 32x32
        h = self.res2(h)
        h = self.res3(h)
        return torch.tanh(self.conv_saida(h))