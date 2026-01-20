import torch.nn as nn
import torch
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )
        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.decoder(x)



class expert(nn.Module):

    """
    Clustering Expert module.
    Calculates soft cluster assignments (Q) using a Student's t-distribution kernel
    between mapped latent features and cluster prototypes.
    """
    def __init__(self, input_dim, hidden_dim, n_clusters, n_views, M, nu=1.0):
        super(expert, self).__init__()

        self.prototypes = nn.Parameter(torch.randn(n_clusters, input_dim))  # [C, D]
        nn.init.xavier_uniform_(self.prototypes)
        self.n_views = n_views
        self.n_clusters = n_clusters
        self.M = M
        self.nu = nu

        self.expert_mapper = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim * M)
        )

    def forward(self, z):

        B, D = z.shape
        C, M = self.n_clusters, self.M

        z_m = self.expert_mapper(z).view(B, M, D)
        # z_m = F.normalize(z_m, dim=-1)
        # proto = F.normalize(self.prototypes, dim=-1)
        proto = self.prototypes

        # efficient squared distance
        z2 = (z_m ** 2).sum(-1, keepdim=True)  # [B, M, 1]
        p2 = (proto ** 2).sum(-1).view(1, 1, C)  # [1, 1, C]
        zp = torch.einsum('bmd,cd->bmc', z_m, proto)  # [B, M, C]

        dist_sq = z2 + p2 - 2 * zp

        q = (1.0 + dist_sq / self.nu) ** (-(self.nu + 1) / 2)
        q = q / (q.sum(dim=-1, keepdim=True) + 1e-8)

        return q.permute(0, 2, 1)

class GatingNet(nn.Module):
    """
    Gating mechanism for Mixture of Experts (MoE).
    """
    def __init__(self, input_dim, num_experts, topk=3, noisy_gating=True, noise_std=1.0):
        super(GatingNet, self).__init__()
        self.topk = topk
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_experts),
        )
        self.noisy_gating = noisy_gating
        self.noise_std = noise_std


    def forward(self, z):

        logits = self.net(z)  # [B E]
        if self.noisy_gating and self.training:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        if self.topk is not None:
            # top-k gating: keep top-k, mask others
            topk_vals, topk_idx = torch.topk(logits, self.topk, dim=-1)
            mask = torch.zeros_like(logits).scatter_(-1, topk_idx, 1.0)
            logits = logits.masked_fill(mask == 0, float('-inf'))
            # gates = gates / (gates.sum(dim=-1, keepdim=True) + 1e-9)
        gates = F.softmax(logits, dim=-1)
        return gates

class Network(nn.Module):
    def __init__(self, input_dim, feature_dim, view_shape, alpha, clusters, num_experts, device):
        super(Network, self).__init__()
        self.input_dim = input_dim
        self.view_shape = view_shape
        self.alpha = alpha
        self.clusters = clusters
        self.num_experts = num_experts
        self.device = device
        self.feature_dim = feature_dim

        self.encoders = nn.ModuleList(
            [Encoder(input_dim[v], feature_dim) for v in range(view_shape)]
        )
        self.decoders = nn.ModuleList(
            [Decoder(input_dim[v], feature_dim) for v in range(view_shape)]
        )

        self.gating = GatingNet(feature_dim, self.num_experts)
        self.experts = expert(feature_dim, 128, clusters, view_shape, self.num_experts)

    def forward(self, x):

        encoders = [encoder(x_v) for encoder, x_v in zip(self.encoders, x)]
        decoders = [decoder(y_v) for decoder, y_v in zip(self.decoders, encoders)]

        # fuse
        q_list = []
        gate_list = []
        for v in range(self.view_shape):
            # Get cluster assignments from experts for current view: [B, C, M]
            q_v = self.experts(encoders[v])  # [B, C, M]

            # Get gating weights for experts: [B, M]
            gate = self.gating(encoders[v]) # [B M]

            # Weighted sum of expert assignments
            q_v = (q_v * gate.unsqueeze(1)).sum(-1) # [B, C]
            q_list.append(q_v)
            gate_list.append(gate)

        q_list = torch.stack(q_list, dim=0) # [V, B, C]

        return q_list, decoders, encoders, gate_list


