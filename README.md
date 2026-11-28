# infergpu

This is a follow on to my infercore project (https://github.com/RachitSharma2001/infercore). That project only ran on CPU. This project runs on specifically on GPU, allowing me to expierement with concepts like kernels and CUDA graphs. It is still on going. 

## Architecture

I split it between following core abstractions:
- Engine
- Scheduler
- Block Manager 
- Model Runner
- KV Cache
- Model implementation 


It applies the concept of PagedAttention used in vLLM. That is specifically the job of the block manager, to manage blocks of gpu memory. 