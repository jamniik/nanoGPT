import time
import torch
import statistics
import tiktoken
from model import GPT,quality_test,clear_model
import copy
import csv
import os

configs = {
    "kv_cache_BF16": {"use_cache" : True,"type" : torch.bfloat16,"quant" : False,"window_size" : 1000,"circular" : False},
    "kv_cache_FP32": {"use_cache" : True,"type" : torch.float32,"quant" : False,"window_size" : 1000,"circular" : False},
    "kv_cache_quant_8": {"use_cache" : True,"type" : torch.int8,"quant" : True,"window_size" : 1000,"circular" : False},
    "kv_cache_quant_16": {"use_cache" : True,"type" : torch.int16,"quant" : True,"window_size" : 1000,"circular" : False},
    "kv_cache_window_size_20": {"use_cache" : True,"type" : torch.float32,"quant" : False,"window_size" : 20,"circular" : True},
    "kv_cache_window_size_40": {"use_cache" : True,"type" : torch.float32,"quant" : False,"window_size" : 40,"circular" : True},
    "baseline": {"use_cache" : False,"type" : torch.float32,"quant" : False,"window_size" : 1000,"circular" : False}
}
def random_prompt(tokenizer,prompt_length):
    vocab_size = tokenizer.n_vocab
    prompt = torch.randint(
        low = 0,
        high = vocab_size,
        size = (1,prompt_length),
    )
    return prompt

def benchmark(model,prompt,max_new_tokens,warmup,repeats,use_cache,type,quant,window_size,circular):
    model.eval()
    times = []
    cached_mb = 0.0
    for i in range (warmup + repeats):
        clear_model(model)
        start = time.perf_counter()
        with torch.inference_mode() :
            cached_mb,output = model.generate(
                prompt.clone(),
                max_new_tokens,
                use_cache = use_cache,
                type = type,
                quant = quant,
                window_size = window_size,
                circular = circular
            )
        elapsed = time.perf_counter() - start
        if i >= warmup:
            times.append(elapsed)
    
    Worst_case = max(times)
    avg = statistics.mean(times)
    return {
        "Worst_case" : Worst_case,
        "Time" : avg,
        "TPS" : (max_new_tokens / avg),
        "Cached_mb" : cached_mb
    }

def compare(model,prompt,max_new_tokens):
    logfile = "performance_log.csv"
    fieldnames = ["Config","Worst_case","Time","TPS","Cached_mb"]
    file_exists = os.path.isfile(logfile)
    with open(logfile,mode = "a",newline ="") as f:
        writer = csv.DictWriter(f,fieldnames = fieldnames)
        if not file_exists:
            writer.writeheader()
        with torch.inference_mode():
            for key in configs:
                score = benchmark(
                    model,
                    prompt,
                    max_new_tokens,
                    2,
                    5,
                    configs[key]["use_cache"],
                    configs[key]["type"],
                    configs[key]["quant"],
                    configs[key]["window_size"],
                    configs[key]["circular"]
                )
                writer.writerow({
                    "Config" : key,
                    "Worst_case" : score["Worst_case"],
                    "Time" : score["Time"],
                    "TPS" : score["TPS"],
                    "Cached_mb" : score["Cached_mb"]
                })
                f.flush()
                

def compare_quality(model,prompt_size,max_new_tokens,tokenizer):
    logfile = "quality_log.csv"
    fieldnames = ["Config","MSE","Top-1_agreement","Cosine_Similarity"]
    file_exists = os.path.isfile(logfile)
    with open(logfile,mode = "a", newline = "") as f:
        writer = csv.DictWriter(f,fieldnames = fieldnames)
        if not file_exists:
            writer.writeheader()
        prompts = []
        for i in range(5): #Z 1 -> 5
            prompts.append(random_prompt(tokenizer,prompt_size))
        model_1 = copy.deepcopy(model)
        with torch.inference_mode():
            for key in configs:
                print("baseline",key)
                mse = []
                top1 = []
                cos = []
                for prompt in prompts:
                    out = quality_test(
                        model = model,
                        use_cache = configs["baseline"]["use_cache"],
                        type = configs["baseline"]["type"],
                        quant = configs["baseline"]["quant"],
                        window_size = configs["baseline"]["window_size"],
                        circular = configs["baseline"]["circular"],
                        model_1 = model_1,
                        use_cache_1 = configs[key]["use_cache"],
                        type_1 = configs[key]["type"],
                        quant_1 = configs[key]["quant"],
                        window_size_1 = configs[key]["window_size"],
                        circular_1 = configs[key]["circular"],
                        max_new_tokens = max_new_tokens,
                        idx = prompt.clone()
                    )
                    mse.append(out["MSE"])
                    top1.append(out["Top-1_agreement"])
                    cos.append(out["Cosine_Similarity"])
                writer.writerow({
                    "Config" : key,
                    "MSE" : sum(mse)/len(mse),
                    "Top-1_agreement" : sum(top1)/len(top1),
                    "Cosine_Similarity" : sum(cos)/len(cos)
                })
                f.flush()

torch.manual_seed(42)
model = GPT.from_pretrained("gpt2")
model.to('cpu')
model.eval()
enc = tiktoken.get_encoding("gpt2")
prompt = torch.tensor([enc.eot_token],dtype=torch.long,device='cpu').unsqueeze(0)
#compare_quality(model,5,50,enc)
compare(model,prompt,50)

