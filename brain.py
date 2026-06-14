import numpy as np


class RobotBrain:

    def __init__(self):
        self.input_size = 24
        self.h1_size = 64
        self.h2_size = 64
        self.output_size = 4

        self.gene_length = (
            self.input_size * self.h1_size
            + self.h1_size
            + self.h1_size * self.h2_size
            + self.h2_size
            + self.h2_size * self.output_size
            + self.output_size
        )

    def forward(self, obs, gene):
        if gene.shape != (self.gene_length,):
            raise ValueError(f"gene shape {gene.shape} does not match {self.gene_length}")

        idx = 0

        def take(shape):
            nonlocal idx
            n = int(np.prod(shape))
            chunk = gene[idx : idx + n].reshape(shape)
            idx += n
            return chunk

        w1 = take((self.input_size, self.h1_size))
        b1 = take((self.h1_size,))
        w2 = take((self.h1_size, self.h2_size))
        b2 = take((self.h2_size,))
        w3 = take((self.h2_size, self.output_size))
        b3 = take((self.output_size,))

        x = np.tanh(obs @ w1 + b1)
        x = np.tanh(x @ w2 + b2)
        return np.tanh(x @ w3 + b3)
