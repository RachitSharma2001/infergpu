
import torch
import torch.nn.functional as F

import triton.language as tl
import triton

@triton.jit
def fused_func(x_ptr, attention_ptr, weight_ptr, bias_ptr, eps, num_cols, output_ptr, output_sum_ptr, block_size: tl.constexpr):
  pid = tl.program_id(axis=0)
  offsets = tl.arange(0, block_size)
  mask = offsets < num_cols
  x = tl.load(x_ptr+num_cols*pid+offsets, mask=mask)
  attn = tl.load(attention_ptr+num_cols*pid + offsets, mask=mask)
  sum = x+attn

  mean = tl.sum(sum, axis=0, dtype=tl.float32) / num_cols

  diff = tl.where(mask, sum-mean, 0.0)
  var = tl.sum(diff*diff, axis=0) / num_cols

  s = tl.sqrt(var+eps)
  v = (sum-mean) / s

  weight = tl.load(weight_ptr + offsets, mask=mask)
  bias = tl.load(bias_ptr + offsets, mask=mask)
  res = tl.mul(v, weight)
  full = tl.add(res, bias)

  tl.store(output_sum_ptr+pid*num_cols+offsets, sum, mask=mask)
  tl.store(output_ptr+pid*num_cols+offsets, full, mask=mask)


  # (x − mean) / sqrt(var + eps) × weight + bias
  # offsets = [i for i in range(output_ptr+num_cols*pid, output_ptr+num_cols*pid+num_cols)]
  # tl.store(output_ptr+offsets, sum)


def fused_add_layernorm(x, attention, weight, bias, eps):
  output = torch.empty_like(x)
  output_sum =  torch.empty_like(x)
  num_programs = len(x)
  grid = lambda f: (num_programs, )
  block_size = triton.next_power_of_2(len(x[0]))
  fused_func[grid](x, attention, weight, bias, eps, len(x[0]), output, output_sum, block_size)
  return output_sum, output