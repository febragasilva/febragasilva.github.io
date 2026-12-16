---
layout: post
title: Gradiente descendente - onde o cálculo encontra a álgebra linear
date: 2026-12-15
description: Uma introdução ao algoritmo central do aprendizado de máquina
tags: machine-learning calculo algebra-linear
categories: estudos
---

## A ideia

Em machine learning, treinar um modelo significa minimizar uma função de perda $$L(\theta)$$. O **gradiente** $$\nabla L(\theta)$$ aponta na direção de maior crescimento de $$L$$, então andamos no sentido oposto:

$$
\theta_{t+1} = \theta_t - \eta \, \nabla L(\theta_t)
$$

onde $$\eta > 0$$ é a taxa de aprendizado.

## Exemplo: mínimos quadrados

Dados $$X \in \mathbb{R}^{n \times d}$$ e $$y \in \mathbb{R}^n$$, a perda é

$$
L(w) = \frac{1}{2n}\lVert Xw - y \rVert^2
$$

e seu gradiente é

$$
\nabla L(w) = \frac{1}{n} X^\top (Xw - y).
$$

## Código

```python
import numpy as np

def gd(X, y, lr=0.1, steps=500):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y) / len(y)
    return w
```

## O que aprendi

- [Seu comentário sobre convergência]
- [Uma dúvida que ficou em aberto]
