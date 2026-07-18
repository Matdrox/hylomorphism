from hylomorphic_transformer import PalamiteNetwork
import torch
import torch.nn as nn
import torch.optim as optim
# ==========================================
# 1. SETUP THE MODEL
# ==========================================
vocab_size = 500  # A tiny vocabulary of 500 possible words
d_model = 64      # The size/complexity of our 'Essence' and 'Energy' vectors
n_heads = 4       # Number of perspectives the model uses to look at context
num_layers = 3    # How deep the network is

print("Building the Palamite Network...")
model = PalamiteNetwork(
    vocab_size=vocab_size,
    d_model=d_model,
    n_heads=n_heads,
    num_layers=num_layers
)

# ==========================================
# 2. SETUP OPTIMIZER & LOSS
# ==========================================
# We only optimize parameters that are allowed to change.
# Because we explicitly froze the Essence table in our architecture,
# the optimizer will only adjust the "Energetic" pathways.
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=0.001)

# The loss function measures how wrong our predictions are
loss_fn = nn.CrossEntropyLoss()

# ==========================================
# 3. CREATE FAKE TRAINING DATA
# ==========================================
batch_size = 2
seq_len = 20

# 'x' is our input sequence of words (represented as numbers)
# 'y' is the target sequence (the words we want the model to predict)
x = torch.randint(0, vocab_size, (batch_size, seq_len))
y = torch.randint(0, vocab_size, (batch_size, seq_len))

# ==========================================
# 4. THE TRAINING LOOP
# ==========================================
print("\nStarting a test training run...")
epochs = 10

for epoch in range(epochs):
    # Clear old memories of mistakes
    optimizer.zero_grad()

    # FORWARD PASS: Run the data through our Orthodox architecture
    logits, final_energy, essence = model(x, is_causal=True)

    # CALCULATE LOSS: How wrong was the model's prediction?
    loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))

    # BACKWARD PASS: Calculate how to adjust the weights to be less wrong next time
    loss.backward()

    # UPDATE WEIGHTS: The network updates its active, energetic parameters
    optimizer.step()

    # THEOLOGICAL UPDATE: Update the eternal "Essence" using the slow Moving Average.
    # This bypasses the normal backpropagation math completely.
    model.update_essence(x, final_energy)

    print(f"Step {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

print("\nTest complete! The Orthodox Architecture successfully runs a forward and backward pass.")
