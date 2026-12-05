import torch
from torch import nn


class AELSTM(nn.Module):
    """
    LSTM autoencoder for windows of CAN frames. The encoder squeezes a whole window into latent_dim
    numbers and the decoder rebuilds the window from them. Trained on normal traffic only, it learns to
    rebuild typical windows, so a high reconstruction error marks a window unlike anything in training.
    """

    def __init__(
        self,
        num_features: int = 26,
        hidden_size: int = 64,
        latent_dim: int = 16,
        sequence_length: int = 64,
        num_layers: int = 1,
    ):
        super().__init__()
        self.num_features = num_features
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim

        self.encoder_lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc_latent = nn.Linear(hidden_size, latent_dim)
        self.fc_unpack = nn.Linear(latent_dim, hidden_size)

        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.output_layer = nn.Linear(hidden_size, num_features)

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        batch_size, seq_len, _ = x.shape

        # The last hidden state is the encoder's summary of the whole window
        _, (hidden_n, _) = self.encoder_lstm(x)
        last_hidden = hidden_n[-1]

        latent = self.fc_latent(last_hidden)
        unpacked = self.fc_unpack(latent)

        # The decoder gets the same vector at every step, so everything it knows about the window has
        # to pass through the bottleneck
        repeated = unpacked.unsqueeze(1).expand(-1, seq_len, -1)

        decoded_seq, _ = self.decoder_lstm(repeated)
        reconstruction = self.output_layer(decoded_seq)

        if return_latent:
            return reconstruction, latent

        return reconstruction