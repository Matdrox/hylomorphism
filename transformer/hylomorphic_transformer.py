import torch
import torch.nn as nn
import torch.nn.functional as F


class PalamiteBlock(nn.Module):
    """
    Enforces structural separation between the frozen identity vector (essence), 
    the active layer-wise state (energy), and the forward-pass attractor (logos).
    Uses a Hadamard product to enforce a dual-source requirement for residual updates (synergy).
    """

    def __init__(self, d_model, n_heads, depth_ratio):
        super().__init__()
        self.d_model = d_model

        self.energy_attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True)

        self.grace_proj = nn.Linear(d_model, d_model)
        self.will_proj = nn.Linear(d_model, d_model)
        self.synergy_out = nn.Linear(d_model, d_model)

        self.emanation_proj = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.depth_ratio = depth_ratio

    def forward(self, energy, essence, logos, attn_mask=None):
        """
        Inputs:
        - energy: (B, S, D) Layer-wise state. Passes gradients, enters attention.
        - essence: (B, S, D) Frozen identity. No gradients, bypassed in attention.
        - logos: (B, S, D) Pre-computed fixed target.
        - attn_mask: (S, S) or (B*H, S, S)
        """

        # 1. Attention over energetic states only.
        # The essence embedding is structurally excluded from Q/K/V computation.
        attn_out, _ = self.energy_attention(
            energy, energy, energy,
            attn_mask=attn_mask
        )

        # 2. Dual-source synergy gating.
        # Global source (grace): pooled from the frozen essence pathway.
        grace_base = essence.mean(dim=1, keepdim=True)  # (B, 1, D)
        grace_features = F.silu(self.grace_proj(grace_base))

        # Local source (will): derived from the live attention output.
        will_features = F.silu(self.will_proj(attn_out))  # (B, S, D)

        # Hadamard product enforces that both distinct sources are causally necessary.
        # If either feature vector is zeroed, the resulting update is zero.
        synergistic_action = self.synergy_out(grace_features * will_features)

        energy_interim = self.norm1(energy + synergistic_action)

        # 3. Forward-pass attractor (teleological pull).
        # Pulls the active state toward a pre-computed fixed target.
        # Pull strength scales with network depth.
        # Risk: `logos` is context-independent, which may hurt deep contextualization.
        pull_strength = 0.1 + (0.5 * self.depth_ratio)
        teleological_pull = pull_strength * (logos - energy_interim)

        # 4. Essence emanation.
        # Re-injects the frozen identity into the active state at each layer.
        emanation = self.emanation_proj(essence)

        energy_out = self.norm2(energy_interim + teleological_pull + emanation)

        return energy_out


class PalamiteNetwork(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, max_seq_len=2048, ema_decay=0.999):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.ema_decay = ema_decay

        # Frozen identity table (essence).
        # Structurally isolated from backpropagation.
        self.essence_table = nn.Embedding(vocab_size, d_model)
        self.essence_table.weight.requires_grad = False

        # Positional embeddings.
        # Added only to the active energetic state, not the sequence-agnostic essence.
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)

        # Forward-pass attractor predictor (logos).
        # Computes a fixed target for each token before the deep forward pass.
        self.logos_predictor = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )

        self.blocks = nn.ModuleList([
            PalamiteBlock(d_model, n_heads, depth_ratio=(l+1)/num_layers)
            for l in range(num_layers)
        ])

        # Final projection reads only from the active state.
        self.final_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x, attn_mask=None, is_causal=False):
        B, S = x.shape
        device = x.device

        if is_causal and attn_mask is None:
            attn_mask = nn.Transformer.generate_square_subsequent_mask(
                S, device=device)

        essence = self.essence_table(x).detach()
        logos = self.logos_predictor(essence)

        positions = torch.arange(
            0, S, dtype=torch.long, device=device).unsqueeze(0).expand(B, S)
        energy = essence.clone() + self.pos_embedding(positions)

        for block in self.blocks:
            energy = block(energy, essence, logos, attn_mask=attn_mask)

        logits = self.final_proj(energy)

        return logits, energy, essence

    def update_essence(self, x, final_energy):
        """
        Out-of-band EMA update for the frozen essence table.
        Uses scatter-mean to properly average updates for duplicate token occurrences in a batch.
        """
        with torch.no_grad():
            B, S, D = final_energy.shape
            x_flat = x.view(-1)
            energy_flat = final_energy.view(B*S, D)

            counts = torch.bincount(
                x_flat, minlength=self.essence_table.num_embeddings).unsqueeze(1)

            sum_energy = torch.zeros(
                self.essence_table.num_embeddings, D, device=x.device)
            sum_energy.index_add_(0, x_flat, energy_flat)

            mask = (counts > 0).float()
            counts_clamped = counts.clamp(min=1)
            mean_energy = sum_energy / counts_clamped

            current_essence = self.essence_table.weight
            updated_essence = self.ema_decay * current_essence + \
                (1 - self.ema_decay) * mean_energy

            self.essence_table.weight.data.copy_(
                torch.where(mask > 0, updated_essence, current_essence)
            )
