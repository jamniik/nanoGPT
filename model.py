"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""
import numpy as np
import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

def compress(x,x_max,x_min,type):
    q_max = torch.iinfo(type).max
    q_min = torch.iinfo(type).min
    scale = (x_max - x_min).clamp_min(1e-8)
    q = (x - x_min.unsqueeze(-1)) / scale.unsqueeze(-1)
    q = (q_max - q_min) * q + q_min
    return torch.round(q).clamp(q_min,q_max).to(dtype=type)
 
def decompress(val,val_max,val_min):
    q_max = torch.iinfo(val.dtype).max
    q_min = torch.iinfo(val.dtype).min
    scale = (val_max - val_min).unsqueeze(-1)
    return (val.float() - q_min) / (q_max - q_min) * scale + val_min.unsqueeze(-1) 

def set_config(model,max_new_tokens,idx,use_cache,type,quant,window_size,circular):
    buffer_cache = torch.zeros(1,GPTConfig.n_head,max_new_tokens + idx.size(1),GPTConfig.n_embd // GPTConfig.n_head).to(dtype=type)
    buffer_window = torch.zeros(1,GPTConfig.n_head,window_size,GPTConfig.n_embd // GPTConfig.n_head).to(dtype=type)
    buffer_min = torch.zeros(1,GPTConfig.n_head,max_new_tokens + idx.size(1))
    for block in model.transformer.h:
        block.attn.type = type
        block.attn.quant = quant
        block.attn.cache = use_cache
        block.attn.window_size = window_size
        if use_cache == True:
            if circular == True:
                buffer_window,buffer_cache = buffer_cache,buffer_window
            block.attn.k_cache = buffer_cache.to(dtype=type).clone()
            block.attn.v_cache = buffer_cache.to(dtype=type).clone()
            
            if circular == True:
                buffer_window,buffer_cache = buffer_cache,buffer_window
            if quant == True:
                block.attn.k_max = buffer_min.clone()
                block.attn.v_max = buffer_min.clone()
                block.attn.k_min = buffer_min.clone()
                block.attn.v_min = buffer_min.clone()

def recover(self,cache,position,T,dtype):
    if self.circular == True and position + T > self.window_size:
        cache_slot = position % self.window_size
        if position % self.window_size == self.window_size - 1:
            k = cache[:,:,:self.window_size,:]
        else:
            k = torch.cat((cache[:,:,(cache_slot + 1):self.window_size,:],cache[:,:,0:(cache_slot + 1),:]),dim = 2).to(dtype)
    else:
        k = cache[:,:,:position + T,:].to(dtype)
    
    return k

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.k_cache = None
        self.v_cache = None
        self.k_min = None
        self.k_max = None
        self.v_min = None
        self.v_max = None
        self.counter = 0
        self.circular = False
        self.window_size = 1000
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.type = torch.float32
        self.cache = False
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = False
        #self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
          #  print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        position = self.counter
        if self.cache == False or position == 0 :
            q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        
        else:
            q, k ,v = self.c_attn(x[:,T - 1:T,:]).split(self.n_embd,dim = 2)
            T = 1
        
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        # If T is bigger than window_size we crop it 
        #We assume that T >= 1 for prefill and T == 1 for Decoding

        if T > self.window_size:
            k = k[:,-self.window_size:,:,:]
            v = v[:,-self.window_size:,:,:]


        if self.quant == True:
            k_max = torch.amax(k,dim = -1)
            v_max = torch.amax(v,dim = -1)
            k_min = torch.amin(k,dim = -1)
            v_min = torch.amin(v,dim = -1)
        
        #Zrob jedna zmiane

        if self.quant == True:
            k = compress(k,k_max,k_min,self.type)
            v = compress(v,v_max,v_min,self.type)
        
        if self.cache == True:
            if T == 1:
                cache_slot = position % self.window_size
                self.k_cache[:,:,(position) % self.window_size,:] = k[:,:,0,:].to(dtype=self.type) 
                self.v_cache[:,:,(position) % self.window_size,:] = v[:,:,0,:].to(dtype=self.type)
                if self.quant == True:
                    self.k_max[:,:,cache_slot] = k_max[:,:,0]
                    self.k_min[:,:,cache_slot] = k_min[:,:,0]
                    self.v_max[:,:,cache_slot] = v_max[:,:,0]
                    self.v_min[:,:,cache_slot] = v_min[:,:,0]
            else:
                self.k_cache[:,:,position:position+T,:] = k.to(dtype=self.type)
                self.v_cache[:,:,position:position+T,:] = v.to(dtype=self.type)
                if self.quant == True:
                    self.k_max[:,:,position:position + T] = k_max
                    self.k_min[:,:,position:position + T] = k_min
                    self.v_max[:,:,position:position + T] = v_max
                    self.v_min[:,:,position:position + T] = v_min
        
            if self.quant == True:
                k = decompress(self.k_cache[:,:,:position + T,:],self.k_max[:,:,:position + T],self.k_min[:,:,:position + T])
                v = decompress(self.v_cache[:,:,:position + T,:],self.v_max[:,:,:position + T],self.v_min[:,:,:position + T])
            else:
                k = self.k_cache[:,:,:position + T,:]
                v = self.v_cache[:,:,:position + T,:]
                
            k = recover(self,k,position,T,q.dtype)
            v = recover(self,v,position,T,q.dtype)
        
        if self.cache == True:
            self.counter+=T

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if T > 1:
                att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
def clear_model(model):
    for block in model.transformer.h:
        block.attn.type = torch.float32
        block.attn.quant = False
        block.attn.cache = False
        block.attn.k_cache = None
        block.attn.v_cache = None
        block.attn.circular = False
        block.attn.counter = 0
        block.attn.window_size = 1000
        block.attn.k_max = block.attn_v_max = None
        block.attn.k_min = block.attn_v_min = None

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        start = self.transformer.h[0].attn
        offset = start.k_cache
        if offset == None:
            offset = 0
        else:
            offset = start.counter

        assert offset + t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(offset, offset + t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,use_cache = False,type = torch.float32,quant = False,window_size = 1000,circular = False):
        buffer_cache = torch.zeros(1,GPTConfig.n_head,max_new_tokens + idx.size(1),GPTConfig.n_embd // GPTConfig.n_head).to(dtype=type)
        buffer_window = torch.zeros(1,GPTConfig.n_head,window_size,GPTConfig.n_embd // GPTConfig.n_head).to(dtype=type)
        buffer_min = torch.zeros(1,GPTConfig.n_head,max_new_tokens + idx.size(1))

        if circular == True:
            buffer_cache = buffer_window

        clear_model(self)
        
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        set_config(self,max_new_tokens,idx,use_cache,type,quant,window_size,circular)

        for position in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            if position == 0:
                idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            else:
                idx_cond = idx
                if use_cache == True:
                    idx_cond = idx[:,-1:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final position and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
        
        sum = 0
        for block in self.transformer.h:
            if block.attn.cache is False:
                continue
            block.attn.cache = False
            
            if block.attn.k_cache != None:
                sum+=block.attn.k_cache.element_size() * block.attn.k_cache.numel()
            if block.attn.v_cache != None:
                sum+=block.attn.v_cache.element_size() * block.attn.v_cache.numel()  
            if block.attn.k_min !=  None:
                sum+=block.attn.k_min.element_size() * block.attn.k_min.numel()  
                sum+=block.attn.v_min.element_size() * block.attn.v_min.numel()  
                sum+=block.attn.k_max.element_size() * block.attn.k_max.numel()  
                sum+=block.attn.v_max.element_size() * block.attn.v_max.numel()  
                
            block.attn.type = torch.float32
            block.attn.k_cache = None
            block.attn.v_cache = None
        print('Cached MB ', sum * 4 / (1024 * 1024))
        return idx
   
def quality_test(model,max_new_tokens,idx,use_cache,type,quant,window_size,circular,model_1,use_cache_1,type_1,quant_1,window_size_1,circular_1):
    clear_model(model)
    clear_model(model_1)
    set_config(model,max_new_tokens,idx,use_cache,type,quant,window_size,circular)
    set_config(model_1,max_new_tokens,idx,use_cache_1,type_1,quant_1,window_size_1,circular_1)

    sum = 0
    sum_cos = 0
    top1_agreement = 0
    for position in range(max_new_tokens):
        if position == 0:
            idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]    
            idx_cond_1 = idx if idx.size(1) <= model_1.config.block_size else idx[:, -model_1.config.block_size:]    
        else:
            idx_cond = idx
            idx_cond_1 = idx
            if use_cache == True:
                idx_cond = idx[:,-1:]
            if use_cache_1 == True:
                idx_cond_1 = idx[:,-1:]

        logits, _ = model(idx_cond)
        logits1, _ = model_1(idx_cond_1)
        
        sum_cos+= F.cosine_similarity(
            logits[:,-1,:],
            logits1[:,-1,:],
            dim=-1
        ).mean()
        
        choice = logits[:,-1,:].argmax(dim = -1)
        choice_1 = logits1[:,-1,:].argmax(dim = -1)
        if choice == choice_1 :
            top1_agreement+=1
        
        mse = 0
        for iterator in range(logits.size(2)):
            mse+=(logits[0,-1,iterator] - logits1[0,-1,iterator]) * (logits[0,-1,iterator] - logits1[0,-1,iterator])
        mse/=logits.size(2)
        sum+=mse
        
        logits = logits[:,-1,:]
        probs = F.softmax(logits,dim = -1)
        idx_next = torch.multinomial(probs,num_samples = 1)
        idx = torch.cat((idx,idx_next),dim = 1)
    
    clear_model(model)
    clear_model(model_1)
    return {
        "Top-1_agreement" : top1_agreement / max_new_tokens,
        "Cosine_Similarity" : sum_cos / max_new_tokens,
        "MSE" : sum / max_new_tokens
    }