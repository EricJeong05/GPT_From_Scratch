import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken # Use OpenAI's tiktoken library for tokenization
import time
from tqdm import tqdm

# Global hyperparameters
# Note: A "sequence" refers to a single chunk of tokens that is used in a single forward/backward pass
block_size = 256 # sequence length
batch_size = 64 # how many independent sequences will we process in parallel
learning_rate = 3e-4 # How "big" of a step we take down the gradient each iteration
num_embeddings = 384  # Number of dimensions per token embedding
num_heads = 6 # Every head is 384/6 = 64 dimensional
num_layers = 6 # Number of transformer blocks (multi-head attention + feedforward) in our model
dropout = 0.2 # To prevent overfitting. Per training step, some neurons are randomly turned off during each training step and each "subnetwork" added back during evaluation

max_iters = 5000 # total number of training iterations
eval_interval = 500 # Eval the model every 500 iterations using val set
eval_iters = 200 # Number of batches to calculate eval on when measuring loss

device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(1337)

# Load the input text file 
with open('tiny_shakespeare/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# ====== Custom tokenizer based on character-level encoding ======
# Here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# Assign each character to a int value and create encode/decode functions
stringToInteger = { ch:i for i,ch in enumerate(chars) }
integerToString = { i:ch for i,ch in enumerate(chars) }

encode = lambda s: [stringToInteger[c] for c in s]
decode = lambda l: ''.join([integerToString[i] for i in l])
# ================================================================

# =============== Tokenizer using tiktoken library ===============
# tiktoken_enc = tiktoken.encoding_for_model('gpt-2')
# vocab_size = tiktoken_enc.n_vocab
# ================================================================

# Train/val split (90/10)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # Use train data if train, val if else
    data = train_data if split == 'train' else val_data

    # Grab batch_size random indexes to grab samples from the data
    random_indices = torch.randint(len(data) - block_size, (batch_size,))

    # Create a (batch_size x block_size) tensor by stacking each sequence into a torch tensor
    x = torch.stack([data[i:i+block_size] for i in random_indices])
    y = torch.stack([data[i+1:i+block_size+1] for i in random_indices])

    # Send batch to device
    x, y = x.to(device), y.to(device)

    return x, y

@torch.no_grad() # This means it disables backpropagation for this function so we dont save the intermediate results and save memory
def estimate_loss():
    out = {}
    # Set model to eval mode
    model.eval()
    for split in ['train', 'val']:
        # Initialize a tensor (0's) to hold losses
        losses = torch.zeros(eval_iters)

        # Calculate the loss over eval_iters batches
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        
        # Average the losses over all eval_iters batches and save to out dict which stores train/val losses
        out[split] = losses.mean()

    # Reset model to train mode
    model.train()
    return out
    
# -------------------------------------------------------------------------------------------------------------------------------------------------
# One head of self attention
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        # Create linear layers for key, query, and value to project the input
        self.key = nn.Linear(num_embeddings, head_size, bias=False)
        self.query = nn.Linear(num_embeddings, head_size, bias=False)
        self.value = nn.Linear(num_embeddings, head_size, bias=False)
        # Create a lower triangular matrix for masking
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, time, channel = x.shape
        k = self.key(x)   # (B,T,head_size)
        q = self.query(x) # (B,T,head_size)

        # Compute attention scores with scaling so that softmax is more stable
        wei = q @ k.transpose(-2, -1) * channel**-0.5 # (B,T,T)

        # Create lower triangular mask so that attention is only applied to current and previous tokens
        wei = wei.masked_fill(self.tril[:time, :time] == 0, float('-inf'))
        # Apply softmax to get attention weights
        wei = torch.softmax(wei, dim=-1) # (B,T,T)

        # Compute the weighted sum of values
        v = self.value(x) # (B,T,head_size)
        out = wei @ v # (B,T,head_size)
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        # Create multiple heads to run in parallel
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Project the concatenated output of all heads back to the original embedding size
        self.proj = nn.Linear(num_heads * head_size, num_embeddings)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # concatenate along the channel dimension
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out
    
# A simple feedforward network
class MLP(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd), # expand to 4 times the embedding size for residual connection
            nn.ReLU(), # ReLU activation
            nn.Linear(4*n_embd, n_embd), # project back to original embedding size
            nn.Dropout(dropout) # Add dropout before adding the residual connection
        )

    def forward(self, x):
        return self.network(x)

# Single transformer block
class TransformerBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.self_attention = MultiHeadAttention(n_head, head_size)
        self.feed_fwd = MLP(n_embd)

        # Normalization layers per sequence
        self.layer_norm1 = nn.LayerNorm(n_embd)
        self.layer_norm2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # The x + ... implements a residual/skip connection that we add back to the input to help with gradient flow
        x = x + self.self_attention(self.layer_norm1(x)) # Layer norm before self-attention, derived from "Pre-LN" transformer
        x = x + self.feed_fwd(self.layer_norm2(x))
        return x
    
class GPTModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token embedding table. Starts out randomly initialized and learned during training
        self.token_embedding_table = nn.Embedding(vocab_size, num_embeddings)
        # Position embedding table. Starts out randomly initialized and learned during training
        self.position_embedding_table = nn.Embedding(block_size, num_embeddings)
        # Create multiple transformer blocks
        self.blocks = nn.Sequential(*[TransformerBlock(num_embeddings, num_heads) for _ in range(num_layers)])
        # Final layer norm
        self.layer_norm = nn.LayerNorm(num_embeddings)
        # Linear layer to project to vocabulary size for logits
        self.lm_head = nn.Linear(num_embeddings, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.layer_norm(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

if __name__ == '__main__':
    model = GPTModel()
    m = model.to(device)
    # print the number of parameters in the model
    print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

    # create a PyTorch optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    start_time = time.time()
    for iter in tqdm(range(max_iters)):
        # Every eval_interval, evaluate the loss on train and val sets & at the last iteration
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss()
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # Sample a batch of data randomly from the training set
        xb, yb = get_batch('train')

        # Evaluate the loss
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    total_time = time.time() - start_time
    print(f"Total training time: {total_time/60:.2f} minutes")

    # Generate from the model:
    # Start with a context of a single zero token
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    # Generate 500 new tokens, decode, and print
    print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
    # Save the generated text to output.txt
    open('output.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))