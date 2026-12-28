import time
import torch
import statistics
import tiktoken
import resource
from model import GPT
from model import jakosc
import copy

def benchmark(model,prompt,max_new_tokens,use_cache,warmup = 2,repeats = 5,type = torch.float32):
    model.eval()
    times = []

    for i in range (warmup + repeats):
        
        for j in model.transformer.h:
            j.attn.cache = use_cache
            j.attn.k_cache = None
            j.attn.v_cache = None
        
        start = time.perf_counter()
        with torch.inference_mode() :
            output = model.generate(
                prompt.clone(),
                max_new_tokens,
                use_cache = use_cache,
                type = type
            )
        elapsed = time.perf_counter() - start
        if i >= warmup:
            times.append(elapsed)
    
    avg = statistics.mean(times)
    return {
        "time " : avg,
        "TPS " : (max_new_tokens / avg)
    }

def porownaj(model,prompt,max_new_tokens):
    with torch.inference_mode():
        baseline = benchmark(model,prompt,max_new_tokens,use_cache = False)
        print(baseline)
        kv_cache = benchmark(model,prompt,max_new_tokens,use_cache = True,type = torch.bfloat16)
        print(kv_cache)

def porownaj_jakosc(model,prompt,max_new_tokens):
    with torch.inference_mode():
        model_1 = copy.deepcopy(model)
        jakosc(
            model = model,
            use_cache = False,
            type = torch.float32,
            model_1 = model_1,
            use_cache_1 = True,
            type_1 = torch.int8,
            max_new_tokens = max_new_tokens,
            idx = prompt.clone(),
            quant = True
        )

model = GPT.from_pretrained("gpt2")
model.to('cpu')
model.eval()
enc = tiktoken.get_encoding("gpt2")
prompt = torch.tensor([enc.eot_token],dtype=torch.long,device='cpu').unsqueeze(0)
for i in range(1):
    porownaj_jakosc(model,prompt,100)

# porownaj(model,prompt,100)
    
#: aktualizuj T 
#
#