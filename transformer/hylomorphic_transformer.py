import torch
import torch.nn as nn
import torch.nn.functional as F


class PrimeMatter(nn.Module):
    """
    Prime Matter:
    Prime matter is pure potentiality without any form.
    In this model, prime matter represents uncontextualized token indices 
    and their initial lookup into high-dimensional space before any structure is applied.
    Holds potential waiting to be actualized
    """

    def __init__(self, vocab_size, embed_size, max_length):
        super(PrimeMatter, self).__init__()
        self.word_embedding = nn.Embedding(vocab_size, embed_size)
        self.position_embedding = nn.Embedding(max_length, embed_size)

    def forward(self, x, device):
        N, seq_length = x.shape
        positions = torch.arange(0, seq_length).expand(
            N, seq_length).to(device)
        # Matter is combination of raw token and position
        # capable of receiving form
        hyle = self.word_embedding(x) + self.position_embedding(positions)
        return hyle


class Morphe(nn.Module):
    """
    Form:
    Organizing principle that actualizes matter.
    Self-Attention mechanism acts as the Form, observing the 'Hyle' 
    the sequence of embeddings imposing structure by determining how each 
    piece of matter relates to the whole, drawing out its contextual essence
    """

    def __init__(self, embed_size, heads):
        super(Morphe, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert self.head_dim * heads == embed_size, "Embedding size divisible by heads"

        self.query_transform = nn.Linear(
            self.head_dim, self.head_dim, bias=False)
        self.key_transform = nn.Linear(
            self.head_dim, self.head_dim, bias=False)
        self.value_transform = nn.Linear(
            self.head_dim, self.head_dim, bias=False)
        self.actualization_layer = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, hyle, mask):
        N = hyle.shape[0]
        seq_len = hyle.shape[1]

        # Splitting matter into multiple heads
        hyle_split = hyle.reshape(N, seq_len, self.heads, self.head_dim)

        queries = self.query_transform(hyle_split)
        keys = self.key_transform(hyle_split)
        values = self.value_transform(hyle_split)

        # Formal cause: calculates how matter relates to other matter
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        # Attention weights define structural Form applied to Matter
        form_structure = torch.softmax(
            energy / (self.embed_size ** (1 / 2)), dim=3)

        # Applying the Form to Matter
        informed_matter = torch.einsum("nhql,nlhd->nqhd", [form_structure, values]).reshape(
            N, seq_len, self.heads * self.head_dim
        )

        actualized_state = self.actualization_layer(informed_matter)
        return actualized_state


class SubstantialForm(nn.Module):
    """
    Substantial Form (Feed-Forward Network):
    Once matter has been informed by its relationships (Morphe), the Substantial Form 
    solidifies its unique identity. Substantial form gives a thing its specific nature. 
    FFN processes informed token independently to finalize its essence.
    """

    def __init__(self, embed_size, forward_expansion):
        super(SubstantialForm, self).__init__()
        self.ffn = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.GELU(),  # GELU acts as the spark of rationality
            nn.Linear(forward_expansion * embed_size, embed_size),
        )

    def forward(self, informed_matter):
        return self.ffn(informed_matter)


class HylomorphicComposite(nn.Module):
    """
    Composite Substance (Transformer Block):
    A physical object is a composite of Matter and Form that cannot exist independently.
    Unites Hyle (residual connections/norm) with Morphe (Attention) and 
    Substantial Form (FFN) to create a higher state of Entelechy (actualization).
    """

    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super(HylomorphicComposite, self).__init__()
        self.morphe = Morphe(embed_size, heads)
        self.norm_matter = nn.LayerNorm(embed_size)
        self.norm_composite = nn.LayerNorm(embed_size)
        self.substantial_form = SubstantialForm(embed_size, forward_expansion)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hyle, mask):
        # Apply Form (Attention) to Matter
        informed_matter = self.morphe(hyle, mask)

        # Substance persists through change (Residual connection)
        composite_stage_1 = self.dropout(
            self.norm_matter(informed_matter + hyle))

        # Solidify the nature of the substance (FFN)
        final_essence = self.substantial_form(composite_stage_1)

        # Final Entelechy (Actualized state)
        entelechy = self.dropout(self.norm_composite(
            final_essence + composite_stage_1))
        return entelechy


class AristotelianTransformer(nn.Module):
    """
    The Aristotelian/Hylomorphic Transformer.
    Takes Prime Matter (tokens), gives it initial potential (Embeddings),
    passes it through a hierarchy of Hylomorphic Composites (Layers) 
    where Form actualizes Matter into higher states of being.
    """

    def __init__(
        self,
        vocab_size,
        embed_size,
        num_layers,
        heads,
        device,
        forward_expansion,
        dropout,
        max_length,
    ):
        super(AristotelianTransformer, self).__init__()
        self.device = device
        self.prime_matter = PrimeMatter(vocab_size, embed_size, max_length)

        self.composites = nn.ModuleList(
            [
                HylomorphicComposite(
                    embed_size,
                    heads,
                    dropout=dropout,
                    forward_expansion=forward_expansion,
                )
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        # 1. From Prime Matter to Hyle (Matter with Potential)
        hyle = self.prime_matter(x, self.device)
        hyle = self.dropout(hyle)

        # 2. Ascending the hierarchy of being (Passing through layers)
        for composite in self.composites:
            # Each layer applies Form to Matter, outputting a new, higher Hyle
            hyle = composite(hyle, mask)

        # The final output is pure Entelechy (Fully actualized representation)
        entelechy = hyle
        return entelechy


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Example input (Prime Matter indices)
    x = torch.tensor([[1, 5, 6, 4, 3, 9, 5, 2, 0], [
                     1, 8, 7, 3, 4, 5, 6, 7, 2]]).to(device)
    mask = None

    model = AristotelianTransformer(
        vocab_size=10,
        embed_size=256,
        num_layers=6,
        heads=8,
        device=device,
        forward_expansion=4,
        dropout=0.1,
        max_length=100,
    ).to(device)

    final_entelechy = model(x, mask)
    print(f"Hylomorphic Transformer Output Shape: {final_entelechy.shape}")
