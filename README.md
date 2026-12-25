# infergpu

This is a follow on to my infercore project (https://github.com/RachitSharma2001/infercore). That project only ran on CPU. This project runs on specifically on GPU, allowing me to expierement with concepts like custom kernels and CUDA graphs.

## Architecture

I split it between following core abstractions:
- Engine
- Scheduler
- Block Manager 
- Model Runner
- KV Cache
- Model implementation 

It specifically applies the following concepts:

- Continous Batching
- KV Cache
- PagedAttention
- Fused Kernels 
- CUDA Graphs 

## My approach to building

This was entirely a learning project. I believe that vibe coding tools are incredibly powerful and I use them a lot at work, but I have found that using them in personal projects leads me to not really learn anything. Even in this day and age, if you want to learn something like inference, you have to write the code by hand yourself. Everything in this repo is written manually by me, except for specific parts of the GPT2 implementation (Attention implementation specifically), and the diagram in this README below.

## Diagram of the flow (disclaimer: made with help of AI)

### Request lifecycle

```mermaid
flowchart TD
    User(["Caller"]) -- "add(prompt)" --> Engine["Engine<br/>tokenizes the prompt, runs step() in a background thread"]
    Engine -- "new Request" --> Waiting[("Waiting queue")]

    subgraph Sched["Scheduler: construct_batch()"]
        Waiting --> Choose{"Can any waiting<br/>request get slots?"}
        Choose -- "yes" --> Prefill["Prefill batch<br/>all prompt tokens of the new requests"]
        Choose -- "no" --> Decode["Decode batch<br/>one token per running request"]
        Running[("Running queue")] --> Decode
        Prefill -- "move to running" --> Running
    end

    BM["Block Manager<br/>free list of KV cache slots"] <-- "request slots" --> Sched

    Prefill --> Runner
    Decode --> Runner

    subgraph Runner["Model Runner: forward_pass()"]
        Meta["Pack the batch into flat 1D tensors and<br/>compute metadata, then copy to GPU buffers"]
        Meta --> Mode{"Prefill?"}
        Mode -- "yes" --> Eager["Run the model eagerly<br/>and drop any captured graph"]
        Mode -- "no" --> Graph["Capture a CUDA graph if there is none,<br/>then replay it"]
        Eager --> Sample["Greedy sampling (argmax)"]
        Graph --> Sample
    end

    Sample --> Out["Engine puts each token on its request's queue"]
    Out -- "token stream" --> User
    Out --> Done{"EOS or max length?"}
    Done -- "no: next step" --> Running
    Done -- "yes: remove request, free slots" --> BM
```

### Model forward pass

```mermaid
flowchart TD
    In["Packed token ids and position ids"] --> Emb["Token embedding + position embedding"]
    Emb --> LN1

    subgraph Block["Transformer block (x12)"]
        LN1["LayerNorm 1"] --> QKV["Compute Q, K, V"]
        QKV -- "write new K, V to write slots" --> Pool[("KV Cache<br/>GPU slot pool per layer")]
        Pool -- "gather each request's K, V slots (PagedAttention)" --> Attn["Attention<br/>causal + same-request mask"]
        QKV -- "Q" --> Attn
        Attn --> Fused["Fused Triton kernel<br/>residual add + LayerNorm 2"]
        Fused -- "normalized" --> MLP["MLP"]
        MLP --> Add["Add"]
        Fused -- "residual sum" --> Add
    end

    Add --> Final["Final LayerNorm"] --> Head["LM head"] --> Logits["Logits"]
```
