# FastMuse

FastMuse 是为 Muse Glimmer 30B FP8-block、W8A8、官方 INT4 W4A8、NVFP4 和多种 GGUF 量化编写的独立 C++20 / CUDA 推理引擎。一个进程持有一份模型，提供命令行、C++ 接口和兼容 OpenAI Chat Completions 的本地服务。运行与构建都不依赖 FastLLM、Python、PyTorch 或 Triton。

支持 **Linux x86-64（glibc）** 和 **Windows x64 文本推理**，均需 NVIDIA CUDA。用 `-DFASTMUSE_ARCH=70`、`75`、`80`、`86`、`89`、`90` 或 `120a` 选择目标架构，默认 `120a`。每个架构使用独立构建目录。Linux CPU 路径默认使用 `-march=native`，请在目标机器上构建。

## 公共运行时

构建使用 [cmake/Runtime.cmake](cmake/Runtime.cmake) 指定的 FastLLM Runtime 版本。单独克隆本仓库即可。首次配置时，若未找到本地源码或已安装的 SDK，CMake 会通过 Git 下载 [Runtime](https://github.com/ztxz16/fastllm-runtime) 的锁定提交。后续构建复用同一构建目录的缓存。Hub 的 C++ 接口随 Runtime 提供，无需克隆平台仓库。

本地开发可传入 `-DFASTLLM_RUNTIME_DIR=/path/to/fastllm-runtime`，也可将源码放在 `third_party/fastllm-runtime` 或与引擎并列的 `fastllm-runtime` 目录。使用已安装的 SDK 时通过 `CMAKE_PREFIX_PATH` 指定安装前缀。离线构建可加 `-DFASTLLM_RUNTIME_FETCH=OFF` 禁止自动下载。

`--cpu` 选用纯 CPU 推理。多节点主机的加载线程、OpenMP 工作线程和权重页自动按节点布置。单节点或策略受限时按普通 CPU 执行。没有新增 CPU/GPU 专家拆分模式。

支持的模型、架构和功能范围见 [acceptance.json](acceptance.json)。

## 构建和运行

需要 CMake 3.24+、Ninja、CUDA Toolkit、cuBLASLt、NVIDIA 驱动、OpenMP、PCRE2 和 RapidJSON。Linux 使用 GCC 和 GNU ld。仓库随附 CUTLASS。安装好 CUDA 后，Ubuntu 用户可以按下面的步骤构建。

```bash
sudo apt install cmake ninja-build g++ libpcre2-dev rapidjson-dev
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16
cmake --install build --prefix "$PWD/dist"
```

### Windows x64 文本推理

在 VS 2022 x64 开发者终端中构建，CPU 需支持 AVX2。将 `C:/deps` 换成包含 `include/rapidjson`、`include/pcre2.h` 和 `lib/pcre2-8-static.lib` 的依赖目录。确保 `nvcc`、CUDA 运行库和 cuBLASLt 在搜索路径中。

```powershell
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTMUSE_ARCH=120a -DCMAKE_PREFIX_PATH=C:/deps
cmake --build build-win --parallel 4
ctest --test-dir build-win --output-on-failure
.\build-win\fastmuse.exe MODEL.gguf --draft DRAFT.gguf --lookahead auto:7 --host-embedding --gguf-a8 --context 4096 --chunk 1024 --threads 4 --serve 8091
```

示例使用默认的 1024 行分块，减少长提示词反复解包权重的次数。显存紧张时可降到 `--chunk 256`。

Windows 支持文本 CLI 和本地 HTTP 服务。MSVC 构建默认关闭 FlashInfer，SM120a 使用通用 cuBLASLt 路径。图像与视频输入、glibc 分配拦截和独立驱动审计仅在 Linux 上提供。Windows 的 `seal()` 只标记推理阶段。

SM75 的原生预填充注意力直接读取环形 KV 并完成门控和写回。单卡或官方 INT4 双卡至少有一路连续输入达到 128 行即可启用。其他格式的双卡按头切分时，使用 16 位 KV 还要求合批至少 384 行且最长历史（含本轮输入）超过 2048。多路输入按请求边界分组，等长请求可以共享一次启动。双卡 Q8 另有直接输出量化分块的路径。

SM75 在部分推测验证场景下让同一请求的四行共享 KV 分块，借用预热时分配的矩阵乘工作区合并结果。普通解码和验证都能在图内根据实际 KV 长度减少分片。归约顺序的变化可能引起浮点差异。

SM80 及以上默认编译 [FlashInfer 预填充后端](https://github.com/ztxz16/fastllm/tree/0f854f02ea3888b5c24273624b79415ddd8b5361/third_party/flashinfer)。单次前向只包含一个请求且连续输入至少 257 行时，默认启用该后端，滑窗回绕时借用 FFN 工作区整理可见的 KV。官方 INT4 在单卡和双卡上使用相同的预填充注意力实现。其他格式在 SM80 和 SM86 双卡按头分片时，BF16 缓存的滑窗层和历史总长不超过 4096 的全局层改用分组注意力，直接写回两卡的输出。更长的全局历史以及 FP8 缓存仍可使用 FlashInfer。仓库已包含所需头文件（基于 v0.6.16.post1，含补丁），无需 Python 包或运行时 JIT。用 `-DFASTMUSE_FLASHINFER_DIR=` 关闭，或用 `-UFASTMUSE_FLASHINFER_DIR` 清除旧构建目录中的设置并恢复默认值。

使用 [RedHatAI/Muse-Glimmer-30B-FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block) 的本地目录。保留全部 safetensors 分片、索引、`config.json` 和 `tokenizer.json`。可选的 [z-lab/Muse-Glimmer-30B-DFlash2](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2) 单独存放，需要 `config.json` 和 `model.safetensors`。权重、分词器及其授权由使用者提供。

Muse Glimmer 1.5 可使用 `nullskymc/Muse-Glimmer-1.5-30B-FP8` 的 12 个分片及对应的 `model.safetensors.index.json`，搭配 [meta-models/Muse-Glimmer-1.5-30B-assistant](https://modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-assistant)。将下方的 M 和 D 换成相应的本地目录即可。

```bash
M=/data/models/Muse-Glimmer-30B-FP8-block
D=/data/models/Muse-Glimmer-30B-DFlash2
F=./dist/bin/fastmuse
"$F" "$M" --chat --prompt '用一句话解释月食。' --tokens 96
"$F" "$M" --draft "$D" --lookahead 10 --tokens 128
"$F" "$M" --draft "$D" --lookahead auto --tokens 128 --path-stats
"$F" "$M" --device 0 --tp 1 --tokens 32
"$F" "$M" --cpu --threads 40 --tokens 8
```

### 1M 上下文

Muse Glimmer 1.5 支持每路 1,048,576 个 token，包含 BOS、聊天模板、输入和预留输出。原生 CLI 用十进制整数指定长度，可通过 `--prompt-file` 读取不超过 64 MiB 的 UTF-8 文本。以下示例使用 1.5 配套的 DFlash2 草稿，关闭推测时去掉最后两个选项及其参数。

```bash
M15=/data/models/Muse-Glimmer-1.5-30B-FP8
D15=/data/models/Muse-Glimmer-1.5-30B-assistant
"$F" "$M15" --context 1048576 --chunk 8192 --chat --prompt-file prompt.txt --tokens 64 \
    --draft "$D15" --lookahead auto
```

主模型和草稿分别校验长度，旧版 128K 草稿不能用于 1M 窗口。Hub 只启用能覆盖主模型完整窗口的草稿。保留默认局部窗口时，上例每路目标 KV 占用 13,702 MiB，五层草稿合计另需 200 MiB KV。请额外预留权重和工作区所需显存。可加 `--tp 1` 将模型分到两张卡。

### Muse Glimmer 1.5 官方 INT4

使用 [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) 和可选的 [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)。保留各自的配置、索引和全部 safetensors 文件。引擎按配置自动识别 fractional_q4，直接运行，无需 Torch 或离线转换。

    M4=/data/models/Muse-Glimmer-1.5-30B-INT4
    "$F" "$M4" --context 8192 --chunk 4096 --chat --prompt "介绍一下张量并行" --tokens 512 \
        --draft "$M4-assistant" --lookahead 15

去掉最后两个选项即可普通解码。Linux CUDA 支持文本、图片和视频，可配固定或自适应草稿。SM70、75、80、86、89、90 和 120a 均可使用双卡。指定 `CUDA_VISIBLE_DEVICES=0,1` 并加上 `--device 0 --tp 1`。官方 INT4 支持单卡和 TP2。无双向 P2P 时自动按列分片。此配方不支持 CPU、混用其他格式的草稿或另选 FP8 KV。

主模型每 256 个权重使用一组原始 4 位编码、FP16 缩放和 FP16 小数偏移。所有投影输入按 token 动态量化到 INT8，包括词表投影。SM75 及以上使用 INT8 Tensor Core。SM70 在超过 64 行的预填充中用 FP16 Tensor Core 计算分组整数点积，INT4 编码和 INT8 激活都能由 FP16 精确表示，累加使用 FP32。小批次继续使用 DP4A。草稿保留 BF16 激活。SM80 及以上直接读取打包的草稿权重，SM70 和 SM75 加载时将草稿展开为一份 BF16 权重。每个矩阵在每张卡上仅存放本卡负责的部分。启用双向 P2P 时，双卡按注意力头切分目标和草稿 KV，按输出通道切分主要投影和词表头。SM70、75 的 INT4 整步图回放最多覆盖 16 行，更大批次直接执行。

INT4 草稿的五层注意力均使用 2048 个 token 的滑窗。顺序预填充时，引擎按请求跳过分块内最后 2048 行之前的草稿 KV 投影，主模型仍处理所有行。如果裁剪会改变短尾块的浮点累加顺序，则保留相应行。启用前缀缓存时保留整块草稿计算。C++ 调用方如需回到提示词中间复用前缀，请设置 `Config::prefix = true`，并遵守缓存的可复用范围。

13 层全局 KV 按官方配方每 32 个元素做一次 fractional Q4 量化和反量化，再写入现有的 16 位缓存。39 层滑窗 KV 不经过该量化。当前版本需要按 16 位 KV 估算显存。

### V100（SM70）

SM70 专用注意力依赖 Volta 的 WMMA 片段布局。请在对应架构的显卡上验证。将 SM70 的 PTX 放到较新显卡上即时编译时，线程持有的矩阵元素可能改变，FP8 推理即使能运行也可能给出错误结果。较新显卡请按实际架构构建。

使用支持 SM70 的 CUDA 工具链构建，已在 CUDA 12.8 上验证。FP8-block 主模型可用单卡、双卡或四卡。Volta 后端使用 FP16 Tensor Core 和 FP32 累加，保留一份重排后的权重。单卡显存不足时，稀疏查表权重可映射到锁页主机内存。W8A8 仍限 SM75 双卡。

```bash
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTMUSE_ARCH=70
cmake --build build70 -j8
CUDA_VISIBLE_DEVICES=0,1 ./build70/fastmuse "$M" --tp 1 --tokens 128
CUDA_VISIBLE_DEVICES=0,1,2,3 FASTMUSE_VOLTA_TP4=1 ./build70/fastmuse "$M" \
    --tp 1 --chunk 8192 --draft "$D" --lookahead auto --tokens 128
```

四卡模式要求恰好四张可见卡且各卡之间支持双向 P2P。可见设备 0 和 1 负责注意力和 KV，设备 2 和 3 参与投影计算。请按实际互连调整 `CUDA_VISIBLE_DEVICES` 的顺序。单卡和双卡运行时取消 `FASTMUSE_VOLTA_TP4`。

### SM75 双卡

在 SM75 上，用独立构建目录选择 Turing 后端。双卡参数指定第二张可见设备的序号。下例使用两张支持双向 P2P 的显卡，单流分块为 4096 行。

```bash
cmake -S . -B build75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTMUSE_ARCH=75
cmake --build build75 -j8
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$M" --tp 1 --chunk 4096 --tokens 128
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$M" --tp 1 --chunk 4096 --draft "$D" --lookahead 7 --tokens 128
```

SM75 双卡还可直接加载 [AMD Muse Glimmer 30B W8A8](https://huggingface.co/amd/Muse-Glimmer-30B-w8a8-llmcompressor) 的两个 safetensors 分片。用下列命令运行单流文本推理。关闭推测时去掉最后两个选项及其参数。W8A8 限这个双卡后端。

```bash
I=/data/models/Muse-Glimmer-30B-w8a8-llmcompressor
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$I" --tp 1 --context 8192 --chunk 4096 --tokens 128 --draft "$D" --lookahead 7
```

默认以贪心方式续写一段 Fibonacci 代码。`--chat` 使用单轮直接回答模板和主模型采样配置，可加 `--greedy` 强制贪心。`--ids` 输出首路 token ID，`--no-eos` 固定输出长度。`--batch N` 在命令行重复同一提示词，适合微基准。测试不同请求请使用 HTTP 或 `build/concurrent`。

### Muse Glimmer 1.5 NVFP4

SM75 和 SM80 及以上后端均可直接加载官方 [NVFP4 主模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) 和 [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)。支持单卡和双卡文本推理，Linux CUDA 还支持图片和视频。使用 `--tp 1` 时根据两张可见卡之间的 P2P 能力自动选择并行方式。主模型、草稿和分词器应使用同一版本。上下文受主模型、草稿模型各自声明的窗口和可用显存限制。

```bash
V="$HOME/models/Muse-Glimmer-1.5-30B-NVFP4"
cmake -S . -B build86 -G Ninja -DFASTMUSE_ARCH=86
cmake --build build86 -j16
CUDA_VISIBLE_DEVICES=0 ./build86/fastmuse "$V" --context 8192 --chunk 4096 --draft "$V-assistant" --lookahead auto --tokens 128
# SM86 双卡示例，SM75 使用对应的 build75 构建
CUDA_VISIBLE_DEVICES=0,1 ./build86/fastmuse "$V" --tp 1 --context 8192 --chunk 4096 --draft "$V-assistant" --lookahead 7 --tokens 128
```

加载时将 E2M1 权重和每 16 个值的 E4M3 缩放系数直接写入同一份分块存储。SM80 及以上的解码和验证内核以 BF16 乘法、FP32 累加，在写回前应用张量级缩放。9 行起复用现有工作区重排激活。各批次使用相同的 8 个 warp 归约顺序。目标模型预填充从 192 行起优先分块展开到共用的 128 MiB 工作区，保留 BF16 激活。SM75 使用 FP16 乘法和 FP32 累加。两条路径均无常驻展开权重。运行 `./build75/test_nvfp4 --bench` 可校验标量参考结果并测量单张卡上的双卡分片。使用源码版 Runtime 和 Nsight Systems 时，可执行 `cmake --build build75 --target nvfp4_trace` 检查解码、验证和预填充的融合算子启动次数。

### GGUF 直接加载

[ggml-org 的 Muse Glimmer 30B GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) 可在上述 CUDA 架构上单卡运行或用 `--tp 1` 分到两卡。仅支持 Muse Glimmer 30B 的网络结构和分词器。支持小端 GGUF v2/v3 和标准分片。分片模型传入首个 `-00001-of-XXXXX.gguf` 文件。目录里只有一套主模型时可直接传目录。若有多套量化或混有 `config.json`、`tokenizer.json`，请指定文件名。

```bash
G="$HOME/models/Muse-Glimmer-30B-GGUF"
F=./build/fastmuse
Q="$G/Muse-Glimmer-30B-Q4_K_M.gguf"
R="$G/dflash-Muse-Glimmer-30B-Q4_0.gguf"
"$F" "$Q" --chat --prompt '给出归并排序的时间复杂度。'
"$F" "$Q" --draft "$R" --lookahead 7 --tokens 256
"$F" "$Q" --tp 1 --batch 4 --draft "$D" --lookahead 7 --serve 8000
```

- `--draft` 可传入 GGUF DFlash 文件，或仅含一套以 `dflash` 开头的草稿的目录。示例中的 Q4_0 草稿没有动态卷积和候选选择器。`--draft "$D"` 则加载原版 BF16 DFlash2。两者共用目标模型的词表和验证逻辑。草稿加速效果取决于并发量和接受率。
- [1.5 GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-1.5-30B-GGUF) 的 DFlash2 草稿含动态卷积和候选选择器。Q4_0 和 Q8_0 候选表均保留原始压缩格式，选词时只解包需要的行。请使用同一版本的主模型和草稿。
- 单卡显存有限时，`--host-embedding` 将主模型的 GGUF 输入嵌入放到映射的锁页内存，`--host-draft` 将 GGUF 草稿的大矩阵放到锁页内存。两项默认关闭，要求对应权重采用原生 GGUF 布局。启用后会占用主存，并可能增加 PCIe 传输耗时。
- Linux 使用 `--image` 或为服务设置 `--media N` 时，自动查找同目录下以 `mmproj` 开头的投影文件，也可指定 `--mmproj FILE`。合并了时间维度的 patch 权重只支持静态图片。纯文本不加载视觉权重。
- 矩阵和词嵌入按每个张量的实际类型读取。支持下表 22 种类型，包括由这些类型组成的 Q4_K_M、Q5_K_M 等混合量化。归一化向量仍要求 F32。遇到未支持的类型、块长不匹配或分片不完整时会拒绝加载。

使用 1.5 的 Q4_K_M 主模型和 Q4_0 草稿时，可以这样运行单路对话和多路服务。

```bash
G="$HOME/models/Muse-Glimmer-1.5-30B-GGUF"
Q="$G/Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
R="$G/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
"$F" "$Q" --draft "$R" --lookahead auto --chat --prompt '请解释为什么会发生月食。' --tokens 256
"$F" "$Q" --draft "$R" --lookahead auto --batch 16 --context 8192 --chunk 4096 --serve 8000
```

| 类型 | 支持的张量 |
|---|---|
| 浮点 | F32、F16、BF16 |
| 基础量化 | Q2_0、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0 |
| K 量化 | Q2_K、Q3_K、Q4_K、Q5_K、Q6_K |
| IQ 量化 | IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS |

## 本地服务

```bash
"$F" "$M" --serve 8000 --model-name fastmuse --batch 4 --context 8192 \
    --chunk 2048 --draft "$D" --lookahead 7
```

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fastmuse","messages":[{"role":"user","content":"只回答 17+8 的结果"}],"reasoning_effort":"none","max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

- 服务只监听回环地址。支持 `/health`、`/v1/models`、`/v1/capabilities`、`/metrics` 和 `/v1/chat/completions`。每个 HTTP 连接处理一个请求，发送 JSON 请求时请提供 Content-Length。
- 独立请求共用一次前向计算，各自维护 KV、采样状态与停止条件。每轮先解码并尝试发送已生成的流式事件，再处理一块待预填充输入。长输入与流式请求同时运行时，调小 `--chunk` 可缩短输出停顿，但会降低预填充吞吐。断开连接会释放槽位。满载返回 HTTP 503。
- 支持 SSE、用量统计、ATEM 工具调用、`reasoning_content` 和 `seed`。HTTP 与 CLI 聊天从主模型 `generation_config.json` 或 GGUF 的 `general.sampling.*` 读取参数，缺失时按 `temperature=1`、`top_p=0.95`、`top_k=64` 补齐。`do_sample=false` 默认贪心。HTTP 请求逐项覆盖默认值，显式 `temperature=0` 使用贪心，`top_k=0` 关闭 top-k 截断。
- HTTP 的 `reasoning_effort` 支持 none、low、medium、high。Glimmer 1.5 还支持 xhigh，默认 xhigh，四档思考强度依次为 8、32、256、512。旧模板默认 high。none 或 `enable_thinking=false` 沿用直接回答模式。1.5 未指定输出上限时最多生成 8192 个 token，并按剩余上下文截短。思考也占用输出预算，可查看 `finish_reason` 区分自然结束和长度截断。实现了常用消息模板子集，未覆盖完整 OpenAI API 或任意 Jinja 模板。
- 独立 CUDA 服务默认开启 `--prefix`，同一进程的空闲槽位可跨请求复用 KV。用 `--no-prefix` 关闭全部跨请求复用。服务供互不信任的用户共享时，建议关闭。Hub 按 `--prefix-cache auto|on|off` 和使用场景决定，默认在 auto、chat、agent 下启用。一次性 CLI 和 C++ 的 `Config::prefix` 仍默认关闭。相同提示完整命中时，用缓存的首 token logits 按本次采样参数重新采样。部分命中只复用滑窗内仍有效的完整预填充分块，不足一块的后缀重新计算。
- 图片和视频的前缀匹配还会核对送入视觉塔的像素、尺寸与帧顺序。相同占位符对应的图片发生变化时，只能复用变化之前的安全前缀。启用媒体和前缀缓存后，视觉特征按槽位保存在映射主存中，另缓存最近两组帧对的投影结果。
- SM75 及以上的 CUDA 服务开启前缀缓存后，默认使用 `--cache-ram auto`。它用锁页主存保存被替换的文本前缀、目标和草稿 KV 及首 token logits。命中主存时需回传 KV，单请求上下文上限保持不变。原槽位内完整命中或直接续写已有前缀时，不需要另存快照。
- 自动预算取两份满上下文文本快照的估算大小、剩余主存的 1/8 和 4096 MiB 三者的最小值。扣除安全余量、服务和媒体预算后不足 2 GiB，或使用 `--host-embedding`、`--host-draft` 时，默认不建主存快照。Hub 的规划预算也会限制实际用量。独立服务可用 `--cache-ram N` 手动指定 MiB，`--cache-ram 0` 仅关闭文本主存快照。查看启动日志的 `prefix`、`cache_ram_mib` 和 `/metrics` 的 `cache_ram` 可确认实际容量、命中与淘汰。
- 纯文本请求的字节上限为 `max(1 MiB, 16 × context 字节)`，1M 窗口下为 16 MiB，包含请求头。开启媒体时固定为 16 MiB。长输入会增加首个 token 的等待时间，请相应调大客户端超时。
- 官方 1.5 INT4 和 NVFP4 的视觉权重在主模型分片中，无需另配 `--mmproj`。INT4 视觉塔混用分组 INT4 和 INT8，NVFP4 视觉塔混用 MXFP8 和 NVFP4。启用媒体时在主卡存一份原始权重，编码时复用空闲的矩阵乘工作区逐个展开投影。纯文本模式不加载视觉塔。可对启用 `--media 320 --chunk 128` 的测试服务运行 `bash tests/media.sh PORT MODEL_NAME`，验证连续换图和双图输入。
- 图像和视频需要 `ffmpeg` 和 `ffprobe`，优先使用 `/usr/bin` 下的程序，找不到时查找 `PATH`。单图上限可用 `--image-tokens` 调整，默认 4096，还受每路媒体预算限制。命令行用 `--image sample.png` 或 `--video sample.mp4`。服务端用 `--media 512` 预留每路视觉 token 上限，消息内传 `image_url` 或 `video_url` 的 base64 data URL。仅支持本地解码，视频需能探测帧率与帧数。媒体预处理同步进行，可能暂时阻塞其他请求。
- SM75 双卡启用直接 TP 且支持双向 P2P 时，原生 BF16 视觉塔默认按注意力头和投影输出行并行计算。每行点积的累加顺序保持不变。可设置 `FASTMUSE_VISION_TP=0` 关闭。INT4、NVFP4、GGUF 以及不满足条件的设备继续用单卡编码。
- Linux 可用 `-DFASTMUSE_CPU_VISION=ON -DOPENBLAS_ROOT=<prefix>` 构建可选 CPU 视觉后端，另需 libnuma。启动时加 `--cpu-vision`，只接受主模型 safetensors 分片中的 BF16 视觉塔；Q8 等 GGUF、`--mmproj` 和 INT4/NVFP4 打包视觉权重不适用。默认构建为 OFF。
- CPU 视觉默认以 BF16 保存权重，激活和工作区使用 FP32。每次线性层计算前将当前矩阵转换为 FP32，复用最大 104 MiB 的临时区并调用 SGEMM。每次完整图片编码需要转换约 19 亿个矩阵权重元素，小图的固定延迟增幅更明显；内存充足或重视小图延迟时，可在启用 CPU 视觉的同时设置 `-DFASTMUSE_CPU_VISION_BF16_STORAGE=OFF`，回退全 FP32 权重。权重和工作区放在 `--cpu-vision-numa` 指定的单一 NUMA 节点，不跨节点回退。BF16 存储下 `--media 512` 的 `--no-prefix` 预算为 3945 MiB，`--media 4096` 为 5161 MiB；OFF 分别为 7507 MiB 和 8723 MiB。`--prefix` 不分配锁页输出，对应预算分别为 3938/5109 MiB 和 7500/8671 MiB，均从 `--cache-ram auto` 和显式主存检查中扣除。`--cpu-vision-cpus` 的列表长度决定线程数并计入预算；未给列表时按 `--cpu-vision-threads`（默认 24）从该节点推导，无法推导则不绑核。绑核失败只告警。
- CPU 视觉全局互斥，一次只编码一张图，并阻塞当前服务循环。`--no-prefix` 使用锁页输出加 H2D，重复图特征缓存关闭；prefix 路径直接写映射主存并支持多模态前缀复用。一个进程只接受一份 CPU 视觉模型与配置，Hub 规划和多实例配置不覆盖此模式。设置 `FASTMUSE_TEST_MODEL=<model-dir>` 后，构建会编译并注册完整 `vision_cpu` 参考对拍测试，可用 `ctest -R vision_cpu` 运行；测试还按存储和 prefix 配置形态硬断言实际预留字节等于预算。两个存储版本可用 `bash tests/vision_cpu_ab.sh FP32_BUILD BF16_BUILD MODEL_DIR [threads] [cpu-list]` 校验构建身份、比较 12 组输出摘要，并执行一次 BF16 完整参考对拍。

## 执行与内存

| 参数 | 默认值 | 行为 |
|---|---:|---|
| `--batch` | 1 | 1 至 64 路，每路独立预留 KV |
| `--context` | 8192 | 每路输入与输出合计上限，最高 1048576，受模型配置、草稿配置和可用内存约束 |
| `--kv-cache-dtype` | `auto` | `auto` 保持原精度。SM75 及以上可选 `fp8`，仅压缩目标模型的全局层 KV |
| `--chunk` | 1024 | 每次预填充最多 8192 行，跨请求合并计算 |
| `--threads` | 16 | 读权重的工作线程数，CPU 模式也用于 OpenMP |
| `--device` | 0 | CUDA 可见设备序号，`--tp 1` 指第二张卡的序号 |
| `--draft` | 关闭 | 外部 BF16 DFlash2、NVFP4 assistant 或 GGUF DFlash。NVFP4 assistant 要求 CUDA 和 safetensors 主模型 |
| `--lookahead` | 7 | 数字 1 至 15 使用固定长度。`auto` 自动选择最多 15 个候选，`auto:N` 指定自动模式的上限。超过 8 路时最多 7 个 |
| `--full-kv` | 关闭 | 保留全部目标 KV 作为对照，局部层注意力仍遵守模型窗口 |
| `--no-graph` | 关闭 | 禁用整步 CUDA Graph，保留预先录制的 cuBLASLt 单算子图 |

加载器先校验模型结构、权重形状与类型，再按最终布局分配空间。多个线程用 pread 和双缓冲直接写入最终位置，每个线程的临时窗口共 16 MiB。Q/K/V/Gate 与 gate/up 在加载时合并。FP8-block 模型的量化矩阵保持原始 FP8 E4M3，每 128×128 块的比例与归一化系数展开为 FP32。词表、视觉和草稿权重保留 BF16。原本需要动态量化的 FP8 投影在 P2P 路径上只量化一次，两卡共享同一组激活值与缩放系数。

SM80 及以上的 FP8-block 后端上，残差和常规中间结果使用 BF16，KV 默认也使用 BF16。SM80 和 SM86 解码及推测验证均直接读取 BF16 激活。超过 16 行的验证按小批次的顺序累加投影结果，注意力使用相同的 8 个 KV 分区。预填充不超过 16 行时也直接读取 BF16 激活。其他设备在输入小于 8 行时直接读取 BF16 激活。按头分片的双卡模式下，少于 8 个请求且总验证行数不超过 16 时，推测验证也保留 BF16 激活和 8 个 KV 分区。其他批次通常按检查点的配置对每 128 个输入动态量化至 FP8。SM80 和 SM86 单卡及双卡在 896 行及以上的预填充中优先保留 BF16 激活，将 FP8 权重逐块展开到共用的 128 MiB 工作区，使用 cuBLASLt 和 FP32 累加。每卡只保留一份所属分片。常规工作区为 32 MiB，SM80 和 SM86 大批次验证按输出行数扩展各计算卡的工作区，最多 65 MiB，与长预填充共用。激活量化和累加顺序的变化可能影响分数接近的候选。

通用 GGUF 路径在加载时按行完成 Q/K 置换、分卡和张量拼接。每个权重块连同比例系数只存一份，保留原始编码。词嵌入按 token 解包。解码直接从压缩块计算点积。支持混合多种编码的 GSQ-RCO 权重。一个目录下有多个主模型时，请指定完整的 GGUF 文件名。

原生 CLI 和 C++ 接口默认对符合条件的 GGUF 主模型与草稿投影使用 INT8 激活（A8）。可用 `--no-gguf-a8` 或 `Config::ggufA8 = false` 关闭。原有的 `--gguf-a8` 仍可显式开启，safetensors 模型不受影响。

A8 适用于输入宽度对齐到对应权重块的短矩阵。SM75 支持 1～16 行和下述大块预填充，其他架构支持 1～8 行。每 32 个激活共享一个 FP32 缩放系数，权重保持原有编码。激活量化可能改变 logits 和草稿接受率。未支持的格式和形状沿用原路径。

SM75 对 GGUF 文本投影按张量选择内核，包含 GSQ-RCO 这类混合量化。输入宽度为 256 的倍数、输出行数为 16 的倍数时，加载器可将 IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_XS、Q2_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K 和 Q8_0 直接重排为 16×256 分块，保留原始编码和缩放，不增加常驻权重。相邻同类型投影可共用一次启动。嵌入、主机映射权重和视觉投影保持原布局。

- 分块权重在寄存器中解包，用 Tensor Core 计算。1～16 行默认使用 INT8 点积。9～16 行时，两个 8 行块共用一次权重读取和解包，覆盖单路 15 草稿验证和双路 7 草稿验证。关闭 A8 后使用 FP16 乘法和 FP32 累加。分块、舍入与归约顺序会影响浮点结果。
- GGUF 主模型无草稿或搭配 GGUF 草稿时，预填充工作区容量达到 128 行后，每卡预留一块跨层共享的 126.75 MiB 临时区。符合条件的投影从 128 行起按块解包并复用权重，避免按输入行重复查表。
- 启用 A8 时，SM75 对至少 512 行、输出宽度至少 1024 的对齐投影使用 INT8 Tensor Core 预填充。相邻的较窄投影可以复用已打包的输入。权重保留原有的 16 或 32 元素分组，Q2_K、Q4_K、Q5_K 的分组偏移单独用 FP32 计算。大块预填充的草稿特征合并仍使用 FP16 分块路径，17～511 行不进行 A8 量化。

统一启动接口使用 `--precision auto|bf16|a8` 选择 GGUF 激活精度。自动档在 SM75 上用 A8。在 SM120 上，仅当使用 BF16 KV、并发不超过 2、上下文不超过 128K，并匹配 Muse Glimmer 1.5 30B GSQ-RCO IQ3_S 单文件布局时选 A8，配套草稿需匹配 Q4_K。其他组合选 BF16。显式指定的精度优先，可用 `--hub --dry-run` 检查解析结果。

- 基础量化、K 量化和 IQ 量化共 20 种类型。单行用 DP4A。2～8 行在 SM70 用 DP4A，SM75 及以上通常用 INT8 Tensor Core。SM80 及以上的 4 行 IQ 投影（每块 256 个权重）将 INT8 激活与缩放系数分区存放，用 DP4A 复用解码后的权重，工作区大小不变。
- SM80 及以上的 A8 矩阵乘按 INT8 Tensor Core 的读取顺序排列激活。每个 32 元素块分成两半，同一半的数据按实际行数连续存储，不足 8 行时无需补齐，缩放系数仍用 FP32。满 8 行时按权重格式选择 4、8 或 16 个 warp 分担 K 维，不增加工作区。浮点归约顺序可能改变。
- SM80 及以上的 A8 矩阵乘中，`IQ3_S`、`IQ3_XXS` 和 `IQ2_S` 每个线程一次解码 8 个相邻权重，共用符号信息。`IQ2_S` 通过线程间交换复用查表结果，保留每 16 个权重各自的缩放系数。8 行验证时，线程块把三种格式各自的码表装入共享内存，其他行数沿用原查表路径。该优化不改变浮点累加顺序，也不需要额外的全局工作区。
- 单行 IQ 投影按权重格式分派。启用 A8 时，IQ2_XXS、IQ3_XXS、IQ4_XS、IQ4_NL 每线程累加 32 个值，其他 IQ 格式累加 16 个值，每组共用同一权重和激活缩放系数。BF16 激活路径保留原累加顺序。
- 浮点权重、主机暂存权重及专用 Q8 分块布局沿用原路径。

SM80 及以上设备的 量化主模型投影（输入宽度为 256 的倍数）可分块解包后使用 cuBLASLt 计算，输入为 BF16，累加为 FP32。启用这条路径时，每张卡复用 128 MiB 的临时区，主卡与原有 32 MiB 工作区共用空间。各层复用预热时捕获的矩阵乘。预填充容量至少 128 行时，原生布局从 65 行起可复用预热的分块矩阵乘，下面的 16×256 分块布局从 192 行切换。单卡 GGUF 主模型搭配 GGUF 草稿时，草稿的特征和 KV 投影在预填充阶段也可复用该工作区。解码和推测验证仍按实际行数执行。

SM80 及以上设备默认保留原生 GGUF 布局供 A8 内核使用。关闭 A8 后，加载时可将 Q4_K、Q4_0、Q8_0 投影直接重排成 16 行、256 列的分块。各块保留原始量化值和缩放信息，占用字节数不变，无需转换模型文件。解码和验证用 Tensor Core 计算整数权重与 BF16 激活的点积，在 FP32 中应用缩放和最小值修正。相邻同类型的 QKV 和 GateUp 投影可合并执行。此路径不适用于嵌入、视觉和候选表。计算顺序发生变化时，分数接近的候选可能交换排名。

对未命中预热计划或其他编码的矩阵，通用内核直接按块计算。Tensor Core 操作数在 SM75 使用 FP16，在 SM80 及以上使用 BF16，均以 FP32 累加。F32 矩阵直接执行浮点点积。不同设备和批形状的计算舍入可能不同。

### 双卡张量并行

在 SM80、86、89、90 和 120a 上，使用 `CUDA_VISIBLE_DEVICES=0,1` 并指定 `--device 0 --tp 1`。引擎在分配权重前检测双向 P2P。两张卡可互访时，FP8-block、官方 INT4、NVFP4 和 GGUF 文本模型自动按头分片。每个权重块只在所属设备常驻一份。

- 主模型和 DFlash2 的注意力、KV 缓存、前馈投影以及共享的词表头在两卡间分配。词嵌入、草稿的动态卷积和候选选择由主卡负责。每轮推测完成后，两卡各自整理被接受路径的 KV。
- Gate 和 Up 的对应通道在同一张卡上计算，激活后再交换结果。O 与 Down 在各卡保留完整的输入维度，按输出列切分。两条流使用跨卡事件同步，可一起捕获和回放 CUDA Graph。
- 贪心解码合并两张卡各自的最佳候选。top-k 为 1 到 64 时，GPU 筛选候选，CPU 完成 top-p 截断和抽样。全词表和更大的 top-k 在 GPU 上复用投影工作区完成稳定排序、top-p 截断和抽样。两条路径都按软截断后的分数排序，同分时优先选择较小的 token ID。显式请求完整 logits 时仍取回全部分数并用 CPU 抽样。

双卡无法启用双向 P2P 时，引擎按主模型投影的输出列分片，仍由两张卡计算。KV、草稿和词表头保留在主卡，建议把显存较大的卡设为主卡。无需新增参数或环境变量。启动日志会显示 `TP2 column parallel` 和传输方式。

- `transport=one-way peer access` 表示副卡可直接读写主卡显存且当前后端支持这条路径。
- `transport=pinned host memory` 表示通过预分配的锁页主机内存中转激活和投影结果。此时关闭跨卡整步 CUDA Graph，速度通常低于双向 P2P。

Hub 受管启动仅为 SM75 W8A8 使用双卡，其余格式使用单卡。

所有 CUDA 架构使用相同的 GGUF 文件校验和加载流程。SM75 双卡有双向 P2P 时，GGUF 主模型无草稿或搭配 GGUF 草稿均可按头切分，并支持双卡 CUDA Graph。主模型和草稿中来自 GGUF 的文本矩阵均为 Q8_0 时，优先使用专用后端。它可以独立选择视觉投影的布局，搭配 BF16 视觉投影也能保留文本加速。混合量化由各卡按矩阵的实际类型分派。缺少双向 P2P 时沿用原有回退路径。

SM75 专用后端运行 Q8_0 主模型时，若一次预填充有至少 192 行，主模型的 QKV、O、GateUp 和 Down 投影按 32 个激活值一组动态量化。INT8 Tensor Core 在组内用 INT32 点积，按各组缩放后使用 FP32 累加。SwiGLU 输出在同一个核函数内量化并写入两卡，Down 直接使用这份结果。较短分块、推测验证、解码及草稿网络保持原计算路径。激活量化会引入小幅数值偏差，不同分块可能得到不同的采样结果。

SM75 对 safetensors 在预热前分块重排权重，每张矩阵只保留一份。FP8 与 BF16 线性层使用 FP16 乘法和 FP32 累加。W8A8 的 416 张文本投影矩阵按输出通道缩放，激活逐 token 动态对称量化，使用 INT8 乘法和 INT32 累加。预填充和解码共用权重，量化缓冲区与重排工作区复用。残差保持 BF16，目标 KV 默认按注意力使用的 FP16 存放。

SM75 专用双向 P2P 路径上，两卡各持一半目标和草稿 KV、一半词表头。FP8-block 和 W8A8 的 BF16 词嵌入按词表行均分，仅保留一份。两卡并行计算注意力和主要投影。FP8-block 和 NVFP4 主模型在预热时为每个并发数和启用的草稿档位捕获整步 CUDA Graph。普通解码和验证都可跨卡回放。单卡 NVFP4 在无草稿或搭配 NVFP4 草稿时也支持逐批次捕获。增大 `--batch` 或增加动态草稿档位会增加预热时间和图占用。

双卡 FP8-block 和 NVFP4 的小批量投影每块最多处理 48 行。更大批次可使用多个行块或分块矩阵乘，窄尾块独立处理。切换算子不影响整步图回放。原生接口最多支持 64 路，固定 7 个草稿时最多验证 512 行。W8A8 和 Q8_0 的整步图仍以 16 行为限。SM75 的单卡 FP8-block 和无双向 P2P 路径仍为大矩阵乘预留展开区。

目标词表完整计算。DFlash2 共享目标嵌入与输出头，只对草稿选取前 16 个候选。叠加转移分数前，草稿按自身配置中的 `output_multiplier` 和 `final_logit_softcapping` 处理候选分数。两项均缺省时保留原始分数。温度大于零时，推测解码统一使用拒绝采样。每步对 16 个候选按温度归一化，按实际草稿分布 `q` 抽取 token，并用它计算下一步的转移分数。目标分布 `p` 由完整词表按请求的温度、top-k 和 top-p 得到。候选 `x` 以 `min(1, p(x)/q(x))` 的概率通过。首次拒绝时从归一化的 `max(p-q, 0)` 采一个替代 token 并结束本轮。全部通过时再从目标分布采一个 token。无草稿时直接从目标分布采样。批形状和数值路径变化可能改变贪心结果，固定随机种子也不能保证不同宽度逐 token 一致。

使用 `--draft` 时可加 `--lookahead auto`，或在 C++ 中设置 `Config::adaptiveDraft = true` 并用 `lookahead` 指定上限。每轮开始前，根据已完成轮次的接受率和耗时估算吞吐。默认自动档包括 0、3、7、15 个候选，指定上限时保留比上限小的档位和上限本身。0 表示普通解码，连续 6 轮后短暂重试草稿。接受率按请求独立记录，新请求即使复用前缀也重新估算。轮时按并发数和贪心、采样模式分别统计，跨请求复用。同一批按各请求的预期输出总量选择共同宽度，剩余上下文不足时逐档缩短。

贪心解码时，在 SM80 及以上单卡和双卡使用带候选选择器的 DFlash2，3 至 15 个候选可以分布在多个分支上。每个位置只看本分支的历史，目标模型逐步决定输出。引擎只将选中路径的 KV 移回连续位置，草稿和目标共用相同的逻辑位置。此时 `--lookahead` 指每轮候选总数的上限，一轮实际接受的 token 数还取决于路径深度。这些设备的 GGUF 和 NVFP4 自动模式在至少 8 路时还可以选择 1 个候选。

满足整图条件的档位在预热时捕获，共享最大宽度的工作区和 KV。切换宽度无需重新捕获。CLI 加 `--path-stats` 可查看 `adaptive_draft` 行，其中 `replays` 包含普通解码，`candidates` 按候选数列出轮次。Runtime 的验证图计数只包含实际执行草稿的轮次。

默认启用原生窗口 KVMem。13 个全局层保留整个历史，39 个局部层保留 2048 个历史位置及一块写入余量。默认每路目标 KV 的字节数为 `1024 × (13 × context + 39 × min(context, 2048 + M))`。M 为预填充、解码和验证所需的最大工作区行数。每路 DFlash2 草稿 KV 的字节数为 `5 × 4096 × min(context, 2048 + M)`。视觉特征另计。具体容量计算见 [layout.h](src/layout.h)。

设置 `--kv-cache-dtype fp8` 后，13 个全局层在写入时直接转换为 E4M3，读入注意力分块时还原为计算所需的精度。每路全局 KV 从每 token 13312 字节降至 6656 字节。39 个滑窗层和草稿沿用原精度。该选项会引入量化误差。KV 仍全部驻留显存，长输入的全局注意力计算量随历史长度增长。

双卡启动 1M 单路文本服务的示例，要求主模型和草稿均支持该窗口。两路各 512K 时改用 `--batch 2 --context 524288`。

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$M" --tp 1 --draft "$D" --lookahead 7 \
    --kv-cache-dtype fp8 --context 1048576 --chunk 2048 --serve 8000
```

推理前分配固定工作区并预热图和形状。Linux 调用 `seal()` 后，进程内受拦截的分配会导致退出码 86。拦截覆盖 glibc 常用分配、内存映射以及链接的 CUDA 分配入口。NVIDIA 驱动内部记账与独立 FFmpeg 子进程不在此保证内。CUPTI 审计独立运行。CPU 模式支持文本，构建与动态链接仍需要 CUDA 库。

## C++ 和 FastLLM Hub

在父项目中使用 `add_subdirectory(fastmuse)` 并链接 `FastMuse::runtime`。公开接口见 [include/fastmuse.h](include/fastmuse.h)。创建 Engine 后先 `warm()`，由同一个调度线程调用 `forward()` 与 `step()`。同一槽位的行必须相邻且位置连续。`forward` 每路取最后一行结果，输出数量传 0 可跳过词表计算。调用者按各路的 `Step::count` 独立更新游标。返回的内部结果仅在下次推理前有效。`seal()` 作用于整个进程，所有宿主侧缓冲也要提前分配，析构前调用 `unseal()`。

`Engine::lastGraphReplay()` 反映最近一次 `forward` 或 `step` 是否回放了整步图。服务仅累计命中整步图的预填充行和多请求解码批次，单算子图不计入。

引擎提供 FastLLM Hub Engine v1、Metrics v1、Launch v1 和统一 CLI 入口。受管启动使用严格内存模式，W8A8 使用 SM75 双卡，其他支持的格式使用单卡。草稿上限为 7。使用原生 CLI 可开启更多格式的 TP2、SM70 四卡和更长的草稿。FastLLM Hub 节点需要包含 `muse_glimmer` 注册项，发行目录单独维护。

在节点上设置下列绝对路径，再启动 FastLLM Hub。没有兼容的 Muse 草稿时省略 `FASTLLM_HUB_FASTMUSE_DFLASH_DIR`。引擎独立运行和受管运行都只读取 Muse 专属的草稿目录，显式配置的目录无效时会拒绝规划。统一 CLI 依赖 `nvidia-smi` 检查可用设备，`--dry-run` 只生成计划。仅使用与原生命令重名的选项时，加 `--hub` 进入规划模式。

```bash
export FASTLLM_HUB_FASTMUSE="$PWD/dist/bin/fastmuse"
export FASTLLM_HUB_FASTMUSE_DIR="$M"
"$FASTLLM_HUB_FASTMUSE" --hub-help
"$FASTLLM_HUB_FASTMUSE" "$M" --context 8K --concurrency 2 --dry-run
fastllm-hub serve muse-glimmer --context 8K --concurrency 2 --dry-run
```

统一 CLI 选用 DFlash2 时，省略 `--draft-tokens` 或传入 `auto` 会在 0、3、7 个候选之间动态选择，计划中的 7 是上限。显式数字保持固定长度。以下示例使用匹配的 DFlash2 草稿，最后一条命令会实际启动本地服务。

```bash
export FASTLLM_HUB_FASTMUSE_DFLASH_DIR="$D"
"$F" --describe-json
"$F" --inspect-json "$M"
request='{"schema":1,"sm":120,"gpu_mib":70500,"host_mib":65536,"profile":"chat","offload":"deny","speculative":"dflash2","context":8192,"concurrency":4,"prefix_cache":"on","draft_tokens":7}'
echo "$request" | "$F" --plan-json "$M"
echo "$request" | "$F" --config - "$M" 8000 fastmuse
```

代码来源与第三方授权见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
