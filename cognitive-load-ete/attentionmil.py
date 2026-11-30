import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class AttentionMIL(nn.Module):
    def __init__(
        self,
        encoder,
        embedding_dim,
        hidden_dim=128,
        num_classes=2,
        window_batch_size=1,
        freeze_encoder=False,
        dropout=0.0,
    ):
        super().__init__()
        if window_batch_size <= 0:
            raise ValueError("window_batch_size must be positive")

        self.encoder = encoder
        self.window_batch_size = window_batch_size
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

        self.attention_v = nn.Linear(embedding_dim, hidden_dim)
        self.attention_u = nn.Linear(embedding_dim, hidden_dim)
        self.attention_w = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, bags):
        task_logits = []
        encoder_device = next(self.encoder.parameters()).device

        for windows in bags:
            embeddings = []
            for window_batch in windows.split(self.window_batch_size):
                window_batch = window_batch.to(encoder_device, non_blocking=True)
                if self.freeze_encoder:
                    with torch.no_grad():
                        embeddings.append(self.encoder(window_batch))
                elif self.training:
                    embeddings.append(
                        checkpoint(self.encoder, window_batch, use_reentrant=False)
                    )
                else:
                    embeddings.append(self.encoder(window_batch))

            h = torch.cat(embeddings, dim=0)
            scores = self.attention_w(
                torch.tanh(self.attention_v(h))
                * torch.sigmoid(self.attention_u(h))
            ).squeeze(-1)
            weights = torch.softmax(scores, dim=0)
            task_embedding = (weights[:, None] * h).sum(dim=0)
            task_logits.append(self.classifier(self.dropout(task_embedding)))

        return torch.stack(task_logits)  # [batch_size, 2]