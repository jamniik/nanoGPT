import time
import torch
import statistics
import tiktoken
import resource
from model import GPT
from model import jakosc
import copy
models = {
    "baseline": {"use_cache" : False,"type" : torch.float32,"quant" : False},
    "kv_cache_BF16": {"use_cache" : True,"type" : torch.bfloat16,"quant" : False},
    "kv_cache_FP32": {"use_cache" : True,"type" : torch.float32,"quant" : False},
    "kv_cache_quant_8": {"use_cache" : True,"type" : torch.int8,"quant" : True},
    "kv_cache_quant_16": {"use_cache" : True,"type" : torch.int16,"quant" : True}
}
def benchmark(model,prompt,max_new_tokens,warmup,repeats,use_cache,type,quant):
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
                type = type,
                quant = quant
            )
        elapsed = time.perf_counter() - start
        if i >= warmup:
            times.append(elapsed)
    
    Worst_case = max(times)
    avg = statistics.mean(times)
    return {
        "Worst_case" : Worst_case
        "time " : avg,
        "TPS " : (max_new_tokens / avg)
    }

def porownaj(model,prompt,max_new_tokens):
    with torch.inference_mode():
        for key in models:
            print(key)
            wynik = benchmark(model,prompt,max_new_tokens,2,5,models[key]["use_cache"],models[key]["type"],models[key]["quant"])
            print(wynik)

def porownaj_jakosc(model,prompt,max_new_tokens):
    with torch.inference_mode():
        for key in models:
            model_1 = copy.deepcopy(model)
            print("baseline",key)
            jakosc(
                model = model,
                use_cache = models["baseline"]["use_cache"],
                type = models["baseline"]["type"],
                quant = models["baseline"]["quant"],
                
                model_1 = model_1,
                use_cache_1 = models[key]["use_cache"],
                type_1 = models[key]["type"],
                quant_1 = models[key]["quant"],

                max_new_tokens = max_new_tokens,
                idx = prompt.clone()
            )

model = GPT.from_pretrained("gpt2")
model.to('cpu')
model.eval()
enc = tiktoken.get_encoding("gpt2")
prompt = torch.tensor([enc.eot_token],dtype=torch.long,device='cpu').unsqueeze(0)
porownaj(model,prompt,50)
porownaj_jakosc(model,prompt,100)

