# FastMuse

FastMuse 是为 Muse Glimmer 30B FP8-block、W8A8 和 GGUF Q8_0 编写的独立 C++20 / CUDA 推理引擎。一个进程持有一份模型，提供命令行、C++ 接口和兼容 OpenAI Chat Completions 的本地服务。运行与构建都不依赖 FastLLM、Python、PyTorch 或 Triton。

当前版本支持 **Linux x86-64、glibc、SM120a 和 SM75**。默认构建面向 SM120a。SM75 文本推理在两张 22 GiB RTX 2080 Ti、CUDA 12.8 上验证。请在目标机器构建，CPU 路径使用 `-march=native`。其他 GPU 架构和 Windows 没有实现。

## 构建和运行

需要 CMake 3.24+、Ninja、GCC、GNU ld、CUDA Toolkit、cuBLASLt、NVIDIA 驱动、OpenMP、PCRE2 和 RapidJSON。仓库随附 CUTLASS。安装好 CUDA 后，Ubuntu 用户可以按下面的步骤构建。

```bash
sudo apt install cmake ninja-build g++ libpcre2-dev rapidjson-dev
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
```

使用 [RedHatAI/Muse-Glimmer-30B-FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block) 的本地目录。保留原始两个 safetensors 分片、索引、`config.json` 和 `tokenizer.json`。可选的 [z-lab/Muse-Glimmer-30B-DFlash2](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2) 单独存放，需要 `config.json` 和 `model.safetensors`。权重、分词器及其授权由使用者提供。

```bash
M=/data/models/Muse-Glimmer-30B-FP8-block
D=/data/models/Muse-Glimmer-30B-DFlash2
F=./dist/bin/fastmuse
"$F" "$M" --chat --prompt '用一句话解释月食。' --tokens 96
"$F" "$M" --draft "$D" --lookahead 10 --tokens 128
"$F" "$M" --device 0 --tp 1 --tokens 32
"$F" "$M" --cpu --threads 40 --tokens 8
```

在 SM75 上，用独立构建目录选择 Turing 后端。双卡参数指定第二张可见设备的序号。以下配置在支持双向 P2P 的两张 22 GiB 卡上测试过，单流时可使用 4096 行分块。

```bash
cmake -S . -B build75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTMUSE_ARCH=75
cmake --build build75 -j8
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$M" --tp 1 --chunk 4096 --tokens 128
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$M" --tp 1 --chunk 4096 --draft "$D" --lookahead 7 --tokens 128
```

SM75 双向 P2P 双卡还可直接加载 [AMD Muse Glimmer 30B W8A8](https://huggingface.co/amd/Muse-Glimmer-30B-w8a8-llmcompressor) 的两个 safetensors 分片。用下列命令运行单流文本推理。关闭推测时去掉最后两个选项及其参数。单卡、CPU、SM120a 和 FastHub 规划目前只支持原有 FP8-block 格式。

```bash
I=/data/models/Muse-Glimmer-30B-w8a8-llmcompressor
CUDA_VISIBLE_DEVICES=0,1 ./build75/fastmuse "$I" --tp 1 --context 8192 --chunk 4096 --tokens 128 --draft "$D" --lookahead 7
```

默认续写一段 Fibonacci 代码。`--chat` 加入关闭思考的单轮模板，`--ids` 输出首路 token ID，`--no-eos` 固定输出长度。`--batch N` 在命令行重复同一提示词，适合微基准。测试不同请求请使用 HTTP 或 `build/concurrent`。

### GGUF 直接加载

支持双向 P2P 的 SM75 双卡可运行 [ggml-org 的 Muse Glimmer 30B Q8_0](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF)。主模型内置分词器。目录里只有一套主模型时可以直接传目录。多套量化放在同一目录时，指定文件名，分片模型指定 `-00001-of-XXXXX.gguf`。混合目录里有 `config.json` 或 `tokenizer.json` 时也请显式传 GGUF 文件。

```bash
G="$HOME/models/Muse-Glimmer-30B-GGUF"
F=./build75/fastmuse
"$F" "$G" --tp 1 --chunk 4096 --chat --prompt '给出归并排序的时间复杂度。'
"$F" "$G" --tp 1 --chunk 4096 --draft "$G" --lookahead 7 --tokens 256
"$F" "$G" --tp 1 --chunk 4096 --draft "$D" --lookahead 7 --serve 8000
```

- `--draft "$G"` 选择目录中以 `dflash` 开头的 Q8_0 DFlash 文件。这份助理模型没有 DFlash2 的动态卷积和候选选择器。使用上文的 `--draft "$D"` 则加载原版 BF16 DFlash2。两者共用主模型的词表和验证逻辑。
- 使用 `--image` 或为服务设置 `--media N` 时，自动查找同目录下以 `mmproj` 开头的投影文件，也可指定 `--mmproj FILE`。当前下载版合并了时间维度的 patch 权重，只支持静态图片。纯文本不加载视觉权重。
- 文件读取层支持小端 GGUF v2/v3、标准分片和 F32、F16、BF16、Q8_0 张量。当前 Muse 后端要求文本矩阵和词嵌入为 Q8_0。其他量化格式在规划阶段报错。

## 本地服务

```bash
"$F" "$M" --serve 8000 --model-name fastmuse --batch 4 --context 8192 \
    --chunk 2048 --prefix --draft "$D" --lookahead 7
```

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fastmuse","messages":[{"role":"user","content":"只回答 17+8 的结果"}],"reasoning_effort":"none","max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

- 服务只监听回环地址。支持 `/health`、`/v1/models`、`/v1/capabilities`、`/metrics` 和 `/v1/chat/completions`。每个 HTTP 连接处理一个请求，发送 JSON 请求时请提供 Content-Length。
- 独立请求共用一次前向计算，各自维护 KV、采样状态与停止条件。已进入解码的请求每轮先执行一步，再处理一块待预填充输入。断开连接会释放槽位。满载返回 HTTP 503。
- 支持 SSE、用量统计、ATEM 工具调用、`reasoning_content`、`temperature`、`top_p`、`top_k`、`seed`。HTTP 默认使用 high 思考强度，`reasoning_effort` 可取 none、low、medium、high。实现了常用消息模板子集，未覆盖完整 OpenAI API 或任意 Jinja 模板。
- `--prefix` 在空闲槽位中寻找可安全读取的最长文本前缀，至少重算最后一个提示 token。默认关闭。启用后同一服务实例会保留其他请求的前缀，适用于可信的本地会话。媒体请求不复用前缀。
- 图像和视频需要 `/usr/bin/ffmpeg` 与 `/usr/bin/ffprobe`。命令行用 `--image sample.png` 或 `--video sample.mp4`。服务端用 `--media 512` 预留每路视觉 token 上限，消息内传 `image_url` 或 `video_url` 的 base64 data URL。仅支持本地解码，视频需能探测帧率与帧数。媒体预处理同步进行，可能暂时阻塞其他请求。文本请求上限约 1 MiB，开启媒体时约 16 MiB，含请求头。

## 执行与内存

| 参数 | 默认值 | 行为 |
|---|---:|---|
| `--batch` | 1 | 1 至 64 路，每路独立预留 KV |
| `--context` | 8192 | 每路输入与输出合计上限，模型最大 131072，受可用内存约束 |
| `--chunk` | 1024 | 每次预填充最多 8192 行，跨请求合并计算 |
| `--threads` | 16 | 读权重的工作线程数，CPU 模式也用于 OpenMP |
| `--device` | 0 | CUDA 可见设备序号，`--tp 1` 指第二张卡的序号 |
| `--draft` | 关闭 | 指向外部 BF16 DFlash2，SM75 支持双卡，SM120a 限单卡 |
| `--lookahead` | 7 | 最多 15 个候选，活跃请求超过 8 路时最多 7 个 |
| `--full-kv` | 关闭 | 保留全部目标 KV 作为对照，局部层注意力仍遵守模型窗口 |
| `--no-graph` | 关闭 | 禁用整步 CUDA Graph，保留预先录制的 cuBLASLt 单算子图 |

加载器先校验模型结构、权重形状与类型，再按最终布局分配空间。多个线程用 pread 和双缓冲直接写入最终位置，每个线程的临时窗口共 16 MiB。Q/K/V/Gate 与 gate/up 在加载时合并。FP8-block 模型的量化矩阵保持原始 FP8 E4M3，每 128×128 块的比例与归一化系数展开为 FP32。词表、视觉和草稿权重保留 BF16。双卡按输出维度分片。FP8-block 在无双向 P2P 时，主卡保留词表和 KV，通过固定的主机缓冲传输。

SM120a 上，残差、KV 和常规中间结果使用 BF16。小于 8 行的目标投影直接读取 BF16 激活，大矩阵按检查点的配置对每 128 个输入动态量化至 FP8。

GGUF 加载时两卡并行读文件。每个读取线程交替使用两块 8 MiB 锁页缓冲，最多 8 个线程。GPU 从映射窗口读取 Q8_0 数据，在一次写入中完成 Q/K 行置换、张量合并和分卡布局。每组 32 个有符号字节及对应的 FP16 缩放值原样保留，词嵌入按 token 解包。加载完成即释放主机窗口，无需中间模型文件或完整的解量化权重副本。

SM75 双卡 Q8_0 在一次预填充有至少 192 行时，主模型的 QKV、O、GateUp 和 Down 投影按 32 个激活值一组动态量化。INT8 Tensor Core 在组内用 INT32 点积，按各组缩放后使用 FP32 累加。SwiGLU 输出在同一个核函数内量化并写入两卡，Down 直接使用这份结果。较短分块、推测验证、解码及草稿网络保持原计算路径。激活量化会引入小幅数值偏差，不同分块可能得到不同的采样结果。

SM75 对 safetensors 在预热前分块重排权重，每张矩阵只保留一份。FP8 与 BF16 线性层使用 FP16 乘法和 FP32 累加。W8A8 的 416 张文本投影矩阵按输出通道缩放，激活逐 token 动态对称量化，使用 INT8 乘法和 INT32 累加。预填充和解码共用权重，量化缓冲区与重排工作区复用。残差保持 BF16，目标 KV 按注意力使用的 FP16 存放。

双向 P2P 可用时，两卡各持一半目标和草稿 KV、一半词表头，并行计算注意力和主要投影。解码和验证在满足图捕获条件时跨卡回放。超过 16 行时，主模型改用分块矩阵乘，直接读取 FP8 或 INT8 权重，在计算中合并激活及跨卡写入。单卡和无双向 P2P 的路径仍为大矩阵乘预留展开区。

目标词表完整计算。DFlash2 共享目标嵌入与输出头，只对草稿选取前 16 个候选。验证阶段从目标分布采样，直至与确定性候选不符，逐路推进已接受位置。批形状和数值路径变化可能改变贪心结果。

默认启用原生窗口 KVMem。13 个全局层保留整个历史，39 个局部层保留 2048 个历史位置及一块写入余量。每路目标 KV 的字节数为 `1024 × (13 × context + 39 × min(context, 2048 + M))`。M 为预填充、解码和验证所需的最大工作区行数。每路 DFlash2 草稿 KV 的字节数为 `5 × 4096 × min(context, 2048 + M)`。视觉特征另计。具体容量计算见 [layout.h](src/layout.h)。

推理前分配固定工作区并预热图和形状。调用 `seal()` 后，进程内受拦截的分配会导致退出码 86。拦截覆盖 glibc 常用分配、内存映射以及链接的 CUDA 分配入口。NVIDIA 驱动内部记账与独立 FFmpeg 子进程不在此保证内。CUPTI 审计独立运行。CPU 模式支持文本，构建与动态链接仍需要 CUDA 库。

## C++ 和 FastHub

在父项目中使用 `add_subdirectory(fastmuse)` 并链接 `FastMuse::runtime`。公开接口见 [include/fastmuse.h](include/fastmuse.h)。创建 Engine 后先 `warm()`，由同一个调度线程调用 `forward()` 与 `step()`。同一槽位的行必须相邻且位置连续。`forward` 每路取最后一行结果，输出数量传 0 可跳过词表计算。调用者按各路的 `Step::count` 独立更新游标。返回的内部结果仅在下次推理前有效。`seal()` 作用于整个进程，所有宿主侧缓冲也要提前分配，析构前调用 `unseal()`。

引擎提供 FastHub Engine v1 和 Launch v1 入口。受管启动的资源规划仅适用于默认 SM120a 单卡，草稿上限 7。SM75 请直接用 CLI 或 C++ 接口。直接调用 CLI 可以使用 TP2 和更长的草稿。FastHub 的引擎注册表和发行目录需要另行维护。

```bash
export FASTHUB_DFLASH_DIR="$D"
"$F" --describe-json
"$F" --inspect-json "$M"
request='{"schema":1,"sm":120,"gpu_mib":70500,"host_mib":65536,"profile":"chat","offload":"deny","speculative":"dflash2","context":8192,"concurrency":4,"prefix_cache":"on","draft_tokens":7}'
echo "$request" | "$F" --plan-json "$M"
echo "$request" | "$F" --config - "$M" 8000 fastmuse
```

代码来源与第三方授权见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。
