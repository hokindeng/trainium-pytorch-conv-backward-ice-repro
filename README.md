# neuronx-cc fails on the backward of some depthwise conv shapes (NCC_IBCG901 "Too many strides!", F139)

**Area:** eager · compiler error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes

The backward pass of a depthwise `Conv2d` in eager mode stops with a compiler error for some input shapes. The forward pass of the same layer runs.

```
Conv2d(6, 6, 3, stride=2, padding=1, groups=6), input 1x6x38x38
  forward ok, loss 0.36688
  backward: RuntimeError: aten::convolution_backward: [NCC_IBCG901] BIRCodeGenLoop assertion error: Too many strides! {{{{0,+,1}[19],+,0}[2],+,19}[3],+,0}[2]

Conv2d(17, 17, 5, stride=1, padding=2, groups=17), input 8x17x36x36
  forward ok, loss 0.33136
  backward: RuntimeError: aten::convolution_backward: [F139] neuronx-cc terminated abnormally
```

Both are deterministic and shape-specific. The stride-2 case with 6 channels fails for maps 38, 40, 42 and 44 and compiles for 36, 37, 39, 41 and 43; the 17-channel case fails at 36x36 and compiles at 34, 35, 37 and 38. In a scan of 29,703 depthwise shapes, 15 stop with `Too many strides!` and 7 with `F139` (5x5 and 7x7 kernels, 9 to 25 channels, maps 26 to 36, batch 2 to 16); each of the 7 fails again when run on its own on an otherwise idle machine. All shapes we found are listed with the scan they come from ([table](https://github.com/hokindeng/trainium-pytorch-depthwise-conv-gradient-repro/blob/main/results/scan.md)).

On another trn2 instance a few days earlier we saw the same kind of failure on two other shapes: `NCC_IBIR549` in the backward of a 9x9 depthwise convolution with 64 channels on a 4x4 map (batch 4), and `NCC_IBCG901` for 3x3 with 16 channels on 16x16 (batch 4). Those two compile on the current instance. [aws-neuron/aws-neuron-sdk#1446](https://github.com/aws-neuron/aws-neuron-sdk/issues/1446) reports a compiler error on the kernel gradient of a stride-2 depthwise convolution from JAX on trn1, which may be related.

The neighbouring shapes that do compile are not all correct: some return a wrong weight gradient without an error, which is [aws-neuron/torch-neuronx#1070](https://github.com/aws-neuron/torch-neuronx/issues/1070).

## Expected

The backward pass compiles, as it does for the same layer with a map one pixel larger or smaller.

## Why it matters

The same model trains at one input resolution and stops with a compiler error at another, and the message does not point to the layer or the shape.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
python run.py 8 17 36 5 1
python run.py 1 6 37 3 2
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (forward and backward of one depthwise convolution at a given shape).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(6, 6, 3, stride=2, padding=1, groups=6), input 1x6x38x38
  forward ok, loss 0.36688
  backward: RuntimeError: aten::convolution_backward: [NCC_IBCG901] BIRCodeGenLoop assertion error: Too many strides! {{{{0,+,1}[19],+,0}[2],+,19}[3],+,0}[2]
RESULT: BUG REPRODUCED (compiler error in the backward pass)

$ python run.py 8 17 36 5 1
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(17, 17, 5, stride=1, padding=2, groups=17), input 8x17x36x36
  forward ok, loss 0.33136
  backward: RuntimeError: aten::convolution_backward: [F139] neuronx-cc terminated abnormally
RESULT: BUG REPRODUCED (compiler error in the backward pass)

$ python run.py 1 6 37 3 2
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
Conv2d(6, 6, 3, stride=2, padding=1, groups=6), input 1x6x37x37
  forward ok, loss 0.31710
  backward ok, weight.grad norm 0.40866
RESULT: works
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1080](https://github.com/aws-neuron/torch-neuronx/issues/1080).

Author: Hokin Deng · License: Apache-2.0
