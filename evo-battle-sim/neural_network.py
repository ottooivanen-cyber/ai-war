"""
Minimal feedforward neural network implemented with plain NumPy.

There is no autodiff/backprop here on purpose: weights are never trained by
gradient descent, they are entirely produced and modified by the genetic
algorithm in evolution.py. The network only needs a forward pass, plus
helpers to flatten/unflatten its weights into a single vector so the GA can
perform crossover and mutation on plain arrays.
"""

import numpy as np


class NeuralNetwork:
    """A single-hidden-layer feedforward network: input -> tanh(hidden) -> output.

    Output activations are NOT uniform, matching what agent.py expects:
    outputs[0], outputs[1] (dx, dy) use tanh (range -1..1), and outputs[2]
    (attack) and outputs[3] (invest -- overnight session Part 2) use sigmoid
    (range 0..1; attack is thresholded at 0.5, invest is used as a
    continuous fraction -- see Agent.act for both).
    """

    def __init__(self, n_inputs: int, n_hidden: int, n_outputs: int, weights: np.ndarray = None):
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.n_outputs = n_outputs

        self.num_weights = (
            n_inputs * n_hidden + n_hidden       # W1 + b1
            + n_hidden * n_outputs + n_outputs   # W2 + b2
        )

        if weights is not None:
            self.set_flat_weights(weights)
        else:
            self.set_flat_weights(self.random_flat_weights(n_inputs, n_hidden, n_outputs))

    @staticmethod
    def random_flat_weights(n_inputs: int, n_hidden: int, n_outputs: int) -> np.ndarray:
        """Small random init as a flat vector -- the genetic algorithm's raw material.

        W1 (input->hidden) is scaled by 1/sqrt(n_inputs) -- standard fan-in-
        aware initialization -- instead of the flat uniform(-1,1) every
        other block still uses. Reasoning: a hidden neuron's pre-activation
        is the SUM of n_inputs terms, each ~weight*input; that sum's typical
        magnitude grows with sqrt(n_inputs) if each weight's scale doesn't
        shrink to compensate, which is exactly what was measured happening
        here -- real trained genomes (N_INPUTS=41) showed 50-60% of hidden
        neurons saturated (|tanh output|>0.95), including at least one
        genome with an output channel (steering dx) observed locked near a
        constant regardless of perceived input. This was present even at
        generation 0 (35% saturation) and worsened with training (->56%),
        confirming it's substantially an initialization/architecture
        artifact, not something evolution broke. Scaling W1 by 1/sqrt(41)
        (~0.156) brings typical pre-activation sums back toward tanh's
        near-linear range regardless of how many inputs the network has,
        without changing W2/biases, which don't have this many-inputs-
        summed-together problem (W2 sums only n_hidden=20 terms, and biases
        are single values) -- see config.py's MUTATION_MAGNITUDE for the
        follow-on question of whether post-init mutation needs a matching
        adjustment (deliberately answered there, not here, since it depends
        on evolution.py's mutation code, not this static initializer)."""
        w1_scale = 1.0 / np.sqrt(n_inputs)
        w1 = np.random.uniform(-w1_scale, w1_scale, size=n_inputs * n_hidden).astype(np.float32)
        rest_size = n_hidden + n_hidden * n_outputs + n_outputs  # b1 + W2 + b2, unchanged scale
        rest = np.random.uniform(-1.0, 1.0, size=rest_size).astype(np.float32)
        return np.concatenate([w1, rest])

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """Run a forward pass. `inputs` shape: (n_inputs,). Returns shape: (n_outputs,)."""
        hidden = np.tanh(inputs @ self.w1 + self.b1)
        raw_out = hidden @ self.w2 + self.b2

        out = np.empty(self.n_outputs, dtype=np.float32)
        out[0] = np.tanh(raw_out[0])                 # dx
        out[1] = np.tanh(raw_out[1])                 # dy
        out[2] = 1.0 / (1.0 + np.exp(-raw_out[2]))    # attack (sigmoid)
        out[3] = 1.0 / (1.0 + np.exp(-raw_out[3]))    # invest (sigmoid -- overnight session Part 2)
        return out

    def get_flat_weights(self) -> np.ndarray:
        return np.concatenate([
            self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()
        ])

    def set_flat_weights(self, flat: np.ndarray) -> None:
        """Unflatten a 1D weight vector back into W1/b1/W2/b2 matrices."""
        flat = np.asarray(flat, dtype=np.float32)
        n_in, n_hid, n_out = self.n_inputs, self.n_hidden, self.n_outputs
        idx = 0

        w1_size = n_in * n_hid
        self.w1 = flat[idx:idx + w1_size].reshape(n_in, n_hid)
        idx += w1_size

        b1_size = n_hid
        self.b1 = flat[idx:idx + b1_size].reshape(n_hid)
        idx += b1_size

        w2_size = n_hid * n_out
        self.w2 = flat[idx:idx + w2_size].reshape(n_hid, n_out)
        idx += w2_size

        b2_size = n_out
        self.b2 = flat[idx:idx + b2_size].reshape(n_out)
        idx += b2_size

    def copy(self) -> "NeuralNetwork":
        return NeuralNetwork(self.n_inputs, self.n_hidden, self.n_outputs, self.get_flat_weights().copy())
