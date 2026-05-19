# Binary mixed-precision quantization: 4-bit and 2-bit only, 3-bit average.
#
# Pass --binary_mixed to eliminate the middle (3-bit) level so that every
# weight-matrix block is quantized to either 2-bit (low salience) or 4-bit
# (high salience).  The equal 50/50 split ensures the average bit width
# remains 3 bits, matching the standard 3-bit SliM-LLM baseline while using
# a coarser, two-level precision scheme.

python run.py \
 huggyllama/llama-7b wikitext2 3bit --groupsize 128 \
 --binary_mixed \
 --device "cuda:0" --tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande

python run.py \
 huggyllama/llama-13b wikitext2 3bit --groupsize 128 \
 --binary_mixed \
 --device "cuda:0" --tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande

python run.py \
 huggyllama/llama-30b wikitext2 3bit --groupsize 128 \
 --binary_mixed \
 --device "cuda:0" --tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande

python run.py \
 huggyllama/llama-65b wikitext2 3bit --groupsize 128 \
 --binary_mixed \
 --device "cuda:0" --tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
