import torch    
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(1337)

#Hyperparameters
batch_size=64
block_size=256
max_iters=5000
eval_intervals=1250
learning_rate=3e-4
device='cuda' if torch.cuda.is_available() else 'cpu'
eval_iters=10
n_emd=384
n_layer=6
n_head=6
dropout=0.2

#Reading the data
with open("input.txt", "r", encoding="utf-8") as f:
    text=f.read()
chars=sorted(list(set(text)))
vocab_size=len(chars)

#Tokenizers
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode=lambda s:[stoi[c] for c in s]
decode=lambda l:"".join([itos[i] for i in l])

# Train and test splits
data=torch.tensor(encode(text),dtype=torch.long)
n=int(0.9*len(data))
train_data=data[:n]
val_data=data[n:]

#Data loading
def get_batch(split):
    data=train_data if split=='train' else val_data
    ix=torch.randint(0,len(data)-block_size,(batch_size,))
    x=torch.stack([data[i:i+block_size] for i in ix])
    y=torch.stack([data[i+1:i+block_size+1] for i in ix])
    x,y=x.to(device),y.to(device)
    return x,y

#Simple Loss is noisy but average loss over multiple batches is a good estimate of the true loss
@torch.no_grad()
def estimate_loss():
    out={}
    model.eval()
    for split in ['train','val']:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y=get_batch(split)
            logits,loss=model(X,Y)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out

#Single Head Layer
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key=nn.Linear(n_emd,head_size,bias=False)
        self.query=nn.Linear(n_emd,head_size,bias=False)
        self.value=nn.Linear(n_emd,head_size,bias=False)
        self.register_buffer('tril',torch.tril(torch.ones(block_size,block_size)))
        self.head_size=head_size
        self.dropout=nn.Dropout(dropout)

    def forward(self,x):
        B,T,C=x.shape
        key=self.key(x) #B,T,head_size
        query=self.query(x) #B,T,head_size

        #compute attention affinities
        wei=query @ key.transpose(-2,-1)*self.head_size**-0.5
        wei=wei.masked_fill(self.tril[:T,:T]==0,float("-inf")) # B,T,T
        wei=F.softmax(wei,dim=-1)
        wei=self.dropout(wei) # We prevent some of the inputs from communicating
        #perform the weighted aggregration of the values
        value=self.value(x) # B,T,head_size
        out=wei@value # B,T,T@B,T,head_size--->B,T,head_size
        return out

#Multi Head Layer: Multiple heads running in parallel
class MultiHeadAttention(nn.Module):
    def __init__(self, head_size,num_of_heads):
        super().__init__()
        self.heads=nn.ModuleList(Head(head_size) for _ in range(num_of_heads))
        self.proj=nn.Linear(n_emd,n_emd) # residual connections projection
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        out= torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.dropout(self.proj(out))
        return out

#Feed Forward:
class FeedForwardNetwork(nn.Module):
    def __init__(self,n_emd):
        super().__init__()
        self.net=nn.Sequential(
        nn.Linear(n_emd,4*n_emd),
        nn.ReLU(),
        nn.Linear(4*n_emd,n_emd), #Residual Proj # *4 just cause the paper said
        nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)

#Block of Transformers
class Block(nn.Module):
    def __init__(self, n_emd,num_head):
        super().__init__()
        head_size=n_emd//num_head
        self.sa=MultiHeadAttention(head_size,num_head)
        self.ffwd=FeedForwardNetwork(n_emd)
        self.ln1=nn.LayerNorm(n_emd)
        self.ln2=nn.LayerNorm(n_emd)
    def forward(self,x):
        x= x+self.sa(self.ln1(x)) #Residual Connection
        x= x+self.ffwd(self.ln2(x)) #Residual Connection
        return x

#Bigram Model
class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Each token reads off the logits for the next token from a lookup table
        self.token_embeddings_table=nn.Embedding(vocab_size,n_emd)
        self.positional_embeddings_table=nn.Embedding(block_size,n_emd)
        self.block=nn.Sequential(*[Block(n_emd,n_head) for _ in range(n_layer)])
        self.ln_f=nn.LayerNorm(n_emd)
        self.lm_head=nn.Linear(n_emd,vocab_size)

    def forward(self,idx,targets=None):
        B,T=idx.shape
        tok_emb=self.token_embeddings_table(idx)#B,T,C
        pos_emb=self.positional_embeddings_table(torch.arange(T,device=device))#T,C
        x=tok_emb+pos_emb#B,T,C
        x=self.block(x)    
    
        logits=self.lm_head(self.ln_f(x))#(B,T,vocab_size)
        if targets is None:
            loss=None
        else:
            B,T,C=logits.shape
            logits=logits.view(B*T,C)
            targets=targets.view(B*T)
            loss=F.cross_entropy(logits,targets)

        return logits,loss

    def generate(self,idx,max_new_tokens):
        for _ in range(max_new_tokens):
            #crop idx to the last block_size token
            idx_cond=idx[:,-block_size:]
            logits,loss=self(idx_cond)
            logits=logits[:,-1,:]#B,C
            probs=F.softmax(logits,dim=-1)
            idx_next=torch.multinomial(probs,num_samples=1)#B,1
            idx=torch.cat((idx,idx_next),dim=1)#B,T+1
        return idx
    
model=BigramLanguageModel()
m=model.to(device)

#Optmizer
optimizer=torch.optim.AdamW(m.parameters(),1e-3)

#Model Training
for iter in range(max_iters):
    if iter%eval_intervals==0:
        losses=estimate_loss()
        print(f"Step {iter}: Train Loss={losses['train']} Val Loss={losses['val']}")
    xb,yb=get_batch('train')
    logits,loss=m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
print(loss.item())

#Generate from the model
print(decode(m.generate(torch.zeros((1,1),dtype=torch.long),max_new_tokens=600)[0].tolist()))