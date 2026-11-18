Zero-SM NCCL：把 GPU 集合通信从 SM 上彻底摘下来

论文：Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication作者：Zhenhao He、Siyuan Shen、Ke Wen、Prajwal Singhania、Shiqing Fan、Youngeun Kwon、Sangkug Lym、Vasudevan Rengasamy、Vishnuswaroop Ramesh、Yicheng Qiang、Craig Belusar、Jeff Hammond、Torsten Hoefler（ETH Zurich + NVIDIA）arXiv：2611.18075

作者：Arthur
链接：https://zhuanlan.zhihu.com/p/2105892924793934296
来源：知乎
著作权归作者所有。商业转载请联系作者获得授权，非商业转载请注明出处。

大模型训练的每一次迭代都在搬数据：参数、激活、梯度。搬运本身要靠集合通信库（NCCL 是实施标准），而 NCCL 的传统做法是在 GPU 的 SM 上跑通信 kernel。文章做的事情很感错——把所有通信 kernel 全部删掉，让 GPU 的通用计算单元一个都不参与通信，数据由拷贝引擎（Copy Engine）和网卡 DMA 搬，同步由 CUDA 流内存操作（stream memory operation）做。代价是延迟变高、host 侧开销变多，收益是被释放的 SM 可以全部拿去算 GEMM。

结论不是“全面胜利”，而是一份相当克制的使用条件清单：大消息、GPU-bound、深流水、才划算。

# 一、SM 是训练里最贵的东西

先看论文开篇的那张图。要让 NVLink 跑满，NCCL 需要的 SM 数量随着互联带宽一代代涨：Pascal 上 8 个，Volta 12 个，Ampere 和 Hopper 各 24 个，Blackwell 上要 32 个。按 SM 总数折算，这已经是整颗 GPU 的 14% 到 22%。

![图 1：左边是 NCCL 跑满 NVLink 所需的 SM 数量及其占比（Pascal 到 Blackwell，8 到 32 个）；中间是一个 144 MiB 的 AllGather 对不同 CTA 数的 GEMM 造成的中位减速；右边是释放 SM 或改用单边 put 后在 15T token 预训练上估算的节省金额。](assets/figure_1.png)

问题在于 GEMM 会启动远超 SM 数量的线程块（论文测的两个 GEMM 分别启动 640 和 512 个线程块，而 B200 只有 148 个 SM），所以 GPU 本来就是满的。通信 kernel 占住一个 SM，就有一个 SM 不能算。单个 B200 节点上，一个 144 MiB 的 AllGather 会让与它重叠的 GEMM 中位减速约 33%（legacy ring）或 6%（对称多播 kernel），而改由拷贝引擎搬数据只要 3.9%。

论文的立场很明确：与其在 SM 上优化通信 kernel 的算法，不如把通信彻底移出 SM。图 1 中间那三个环形标记还揭示了一个反直觉现象——legacy ring 在 4 到 8 个 CTA 时反而比 Zero-SM 快 3.2 到 5.6 倍，也就是说"少用 SM"这条路在极小消息上是不成立的。

# 二、背景：两级互连与三类搬运工

GPU 集群是两级结构。scale-up 域内的 GPU 内存互相 load/store 可达（NVLink + NVSwitch，或 PCIe peer access），Blackwell 上 NVLink5 给到每 GPU 1.8 TB/s（单向 900 GB/s）；scale-out 网络用支持 RDMA 的网卡把各个 scale-up 域连起来，当前 DGX 每节点最多 8 块 400 Gb/s 的 IB 或 RoCE 网卡。

三类搬运工的能力边界决定了这篇论文的设计空间：

拷贝引擎（CE）执行 cudaMemcpyAsync 这类操作，一旦发射就不占 SM。相比之下 TMA（Tensor Memory Accelerator）虽然把结构化搬运从线程里卸载出去，但仍然需要 SM 上的 kernel 去发射和同步它。网卡的 DMA 引擎通过 GPUDirect RDMA 直接读写 GPU 内存，也可以和 SM 并行工作。

SM 上的 kernel 是唯一能做条件控制流的东西——轮询标志、执行 barrier、跟踪完成状态。这也正是最难卸载的部分。

NCCL 的集合通信是 host-initiated 的：CPU 在 CUDA stream 上入队操作，GPU 执行。设备端发起的 API（NVSHMEM、NCCL 的 GIN）从 kernel 内部发操作，能做融合，但必须要 SM。所以 Zero-SM 只针对 host-initiated 路径。

另外论文用到了 NCCL 的对称内存注册（symmetric registration）：所有 rank 集体注册一块缓冲区，注册时每个 peer 就知道别人的地址。这一条被用在三个地方——CE 直接往 peer 的用户缓冲区里拷、网卡用 GPUDirect RDMA 拿到远端地址做单边写、signal 位置也这样注册所以能通过 NVLink 和网络被写。

# 三、两条硬约束与整体架构

整个设计只围绕两条要求展开：

R1：不碰 SM。 零 SM 操作不得启动 GPU kernel、不得占用 SM 资源。

R2：保住 CUDA 流语义。 零 SM 操作必须能和其他 CUDA 操作组合，必须是流序的——同一流里前面的工作完成后它才开始，它完成后后面的工作才开始。

![图 2：Zero-SM NCCL 对 NCCL on-stream host API 的整体架构。上半部分是原有的基于 SM 的通信能力（对称/legacy kernel、AllReduce 等带算术的集合通信），下半部分是新增的零 SM 路径：scale-up 用拷贝引擎搬数据，scale-out 用 proxy 线程加网卡 RDMA，两条路径的同步都交给流内存操作。](assets/figure_2.png)

卸载策略分两条路：scale-up 域内的数据交给 CE；跨节点的数据由 CPU proxy 线程向网卡提交 RDMA。两条路的同步都由 CUDA 流内存操作负责（cuStreamWriteValue64 / cuStreamWaitValue64 这类，能作为流的一部分写或等一个内存位置，不启 kernel）。因为缓冲区和 signal 都做了对称注册，发送方可以直接把数据推进 peer 的缓冲区，不需要中转拷贝，也不需要运行时交换地址。

支持范围要说清楚：Zero-SM 只覆盖不含算术的集合通信——AllGather、AlltoAll、Gather、Scatter。这类操作本质是成对搬运加同步，正好是 CE 和 proxy 线程能无 SM 执行的形态。AllReduce、ReduceScatter 需要对数据做归约，目前不在零 SM 模式里。

# 四、单边原语：PutSignal 与 WaitSignal

论文新增了两个单边 RMA API。ncclPutSignal 把数据传输到远端 peer 并在完成时更新远端的一个 signal；ncclWaitSignal 阻塞 CUDA 流直到 signal 到达指定值。两者都不启 kernel。上层用户可以拿它们拼自定义通信模式（流水化交换、应用定制的 all-to-all 变体），后面的集合通信也是用同一套机制搭的。

为避免竞争，每个 signal 位置用单调递增的序列号而不是布尔量：序列号从 0 开始，每次操作加一，每次等待都阻塞到 signal 达到当前操作的序列号，这样上一轮的陈旧值不可能让它提前解阻塞。

## 4.1 scale-up 路径：为什么要写两次

![图 3：ncclPutSignal 与 ncclWaitSignal 的两条协议路径。上方 A 面板是 scale-up（NVLink/PCIe/NVSwitch）：CE 拷数据、流内存操作写本地 staging word、再由第二次 CE 拷把序列号推到对端的 signal 位置。下方 B 面板是 scale-out：主线程建 descriptor 入队，proxy 线程轮询并驱动 RDMA，用 ready/done 两个标志和流内存操作对接。](assets/figure_3.png)

rank S 往 rank R 发数据时，主线程在 S 的流上依次入队三步：一次设备到设备的拷贝（S 的本地缓冲到 R 的对称注册缓冲，由 CE 执行）；一次流内存操作，把当前序列号写进 S 上设备内的一个 staging word；第二次设备到设备拷贝，把 staging 的序列号复制到 R 的 signal 位置。

为什么发布一个序列号要两步？论文给的理由很扎实：流内存操作不能对准远端 GPU 的内存，所以往 peer 内存写的唯一无 SM 通道是 CE；而当前 CUDA 暴露的 CE 拷贝只搬字节、没有原子操作，不能对目的地址做自增，值必须已经在设备内存里才能充当拷贝源；host 侧计数器也不能当源，因为它在 pageable memory 里，从它拷贝会强制一次隐式的 CPU-GPU 同步。所以只能用流内存操作先把值落到本地，再拷过去。

接收端 R 调 ncclWaitSignal，阻塞 R 的流直到 signal 达到期望序列号。因为 CE 传输和 signal 写都是流序的，signal 一定只在数据搬完之后才写出去。

## 4.2 scale-out 路径：主线程与 proxy 线程握手

跨节点更难，因为现有的 GPU 发起网络路径都靠 SM kernel 去触发、轮询或处理网络活动，违反 R1；而纯 host 驱动的网络 API（IB verbs、MPI 单边操作）在 CUDA 流调度之外执行，直接用会破坏 R2——CPU 可能在 GPU 还没产出数据时就把传输发出去，或者 GPU 在网络传输完成前就消费了接收缓冲。

Zero-SM 的做法是让主线程和 NCCL 已有的 CPU proxy 基础设施配合，用一个专门的 RMA proxy 进度线程驱动单边网络操作：

主线程为网络操作建 descriptor（含源缓冲、目的窗口、单调序列号），追加到 CPU 内存队列；descriptor 关联 ready 和 done 两个控制标志，按平台放在 GDRCopy 映射的 GPU 内存或 CUDA host memory 里。然后主线程在流上入队 cuStreamWriteValue64(ready, seq)——它只在此前所有流操作完成后才生效，所以 ready 到达就说明源缓冲已经有效；再入队 cuStreamWaitValue64(done, seq) 阻塞流，然后立刻返回。proxy 线程轮询 descriptor 队列和 ready 标志，就绪后通过网卡插件 API（iput / iput_signal）发起 RDMA，用插件的 test 函数等完成，完成后把序列号写进 done 标志解阻塞。

远端 signal 更新通过 NCCL 的网络插件接口暴露成一个有序的 put-with-signal 操作。具体机制因后端而异：IB 后端可以在 payload 写之后用一个 RDMA 原子操作（比如 fetch-and-add）实现，其他插件（包括非 IB 的 AWS EFA）可以用自己的原生机制提供同样的顺序语义。所以 Zero-SM 不依赖某一种网卡原语，只依赖插件保证"signal 在 payload 完成后可见"。

## 4.3 CUDA graph 里的陈旧信号

以上序列号方案假设 host 每次入队新操作时都能给出新的期望值。但 CUDA graph 捕获时流操作只记录一次、之后反复回放，记录在 graph 里的等待条件无法每次回放都改。如果 graph 捕获的是等 signal 值 k，而上一次回放把 signal 留在了 k 或更大，这次回放就可能立刻通过，根本没观察到新事件。

解法是在捕获到 graph 时切到"回放安全"的标志协议：被捕获流等待的每个 signal 位置变成 graph 私有标志，由生产者在同一次回放里置位、消费者复位，这样每次回放都从相同的标志状态开始，只有看到一次新的跳变才能继续。代价是每次带信号的传输多几个用于复位和确认的流内存操作。

# 五、把 AllGather 拆成三段

N 卡 AllGather 里每张卡贡献一个 chunk、收下其余 N-1 个。协议分三个逻辑阶段：就绪 barrier（每张卡用 CE 拷贝把自己的 ready 标志发布给 peer，再用流内存操作等到其他 N-1 个标志到齐，确保目的缓冲可以写）、数据广播（每张卡用 CE 把本地 chunk 拷进所有 peer 输出缓冲的对应槽位）、全局完成 barrier（所有 rank 传完之后才允许后续 CUDA 工作消费结果）。

朴素实现会发出大量 host 侧 CUDA 调用，中小消息上这个开销很显著。论文用了三招：

批量提交。 数据搬运上，当平台支持时用一次 cudaMemcpyBatchAsync 提交所有成对拷贝；同步上用 cuStreamBatchMemOp 把 ready 和完成 barrier 合并成批量流内存操作。大批量时还会在每隔可配置数量的 CE 传输后插一次批内同步，限制未同步的在途数据量。

多播。 本地 scale-up 域有 NVLS 多播时，同步和数据搬运都走多播：一次发到多播地址的 CE 拷贝由 NVLink fabric 可靠地送达组内每个 GPU，替代 N-1 次单播，发送方自己的 chunk 也不需要单独自拷贝。但多播以最拥塞的那个目的地的速度前进，会拉低有效峰值带宽，所以调优器只在尺寸阈值以下让数据走多播，更大的传输回退到单播（尾部延迟隐藏得更好）。同步永远优先多播，因为 barrier 本来就是给每个 peer 发同一个标志。

让同 GPU 拷贝也走 CE。 out-of-place 集合通信还要在卡内拷自己那份 chunk，而 cudaMemcpyAsync 对同设备拷贝默认走 SM（SM 更能压满 HBM）。Zero-SM 用 cudaMemcpyFlagPreferOverlapWithCompute 强制它走 CE，用一点本地拷贝速度换零 SM 保证。这个损失通常看不出来，因为自己那份只占输出的 1/N，而且和 peer 拷贝并发执行。

多域拓扑下用分层 AllGather：把各 scale-up 域里 local rank 相同的 GPU 视作一条 rail，rail 内用 RMA proxy 跨节点交换，CE 负责在域内分发。

![图 4：两节点、每节点两 GPU、每 rank 贡献两个 chunk 的分层 AllGather。上半部分画的是跨 scale-up 与 scale-out 域的数据移动，实心块表示已到位的 chunk、虚线块表示空槽；下半部分是 rank 0 的 CUDA 流、CE 和 proxy 线程的时间线，标号 1 到 5 对应正文的五个步骤。](assets/figure_4.png)

五个阶段是：rail 间入口 barrier（proxy 组一批零字节 put-with-signal）；把本 rank 的切片拆成 chunk、组成一个 RMA PutGroup descriptor 由流内存操作提交给 proxy；流上做 scale-up CE barrier 并把自己那份广播给域内其他 GPU；流水化的接收与散播——每个 chunk 一到就立刻用批量 CE 拷贝从 rail GPU 的接收缓冲散到域内其他 GPU，而不是等整个网络交换结束，这一条是分层算法真正的性能来源；最后等所有出方向 put 完成，再做一次 scale-up barrier 防止后续工作提前消费。

chunk 有固定最大尺寸，这个参数在"网络到达与本地散播的重叠"和"每 chunk 同步开销"之间做权衡。大消息多节点时，流水化和 ring 两种 rail 调度更好，调优器按节点数和每 rank 消息大小在三者间选。

# 六、微基准：大消息赢，小消息输

评测在两套处于 scale-up 设计空间两端的系统上做。GB200 NVL72 上整个 18 节点机柜构成一个 NVLink 域，所以 72 GPU 以内的实验全走 CE 路径；B200 NVL8 上每个节点自成一个 NVLink 域，所有多节点集合通信都走分层路径。

| 平台 | GB200 NVL72 | B200 NVL8|
|:---:|:---:|:---:|
| 每节点 GPU 数（SM 数） | 4(148) | 8(148)|
| NVLink 域| 18 节点 / 72 GPU | 1 节点 / 8 GPU |
| NVLink | NVLink5，900 GB/s 单向 | 同左 |
| scale-out 网卡 | 4 × 400 Gb/s 每节点 | 8 × 400 Gb/s 每节点 |
| CPU | Grace（aarch64） | 2 × Xeon Platinum 8570 |


点对点上，NVLink 内的 CE put 延迟高于 Send/Recv kernel（8 字节时 16.7 µs 对 9.7 µs），但从 64 KiB 起反超，4 GiB 时 773 GB/s 对 658 GB/s。跨节点时 proxy 驱动的 put 把延迟砍半（8 字节 15.9 µs 对 31.4 µs），三者都能压满 50 GB/s 的单 rail，而 VCCL 默认模式只有 27 GB/s。

![图 5：B200 NVL8 上按消息大小的点对点延迟（上排）与带宽（下排），左列是节点内 NVLink，右列是跨两节点的一条 400 Gb/s rail。大消息下零 SM 的 put 追平或超过基于 SM 的 Send/Recv。](assets/figure_5.png)

AllGather 的结果更能说明取舍：

| 实现（单 NVLink 域，4 GiB） | 总线带宽 | 1 KiB 时延 |
|:---:|:---:|:---:|
| Zero-SM（CE） | 714–746 GB/s | 25–29 µs |
| NCCL 对称核（STMC） | 537–678 GB/s | 12–18 µs |
| NCCL legacy ring | 613–698 GB/s | 12–18 µs |

CE 在 bulk 尺寸上比 SM kernel 快，原因是 Blackwell 上 CE 发出的 NVLink 事务比 SM 发起的拷贝更宽。代价是更高的延迟地板：每个 CE 集合通信都从 host 发射、经流内存操作同步，1 KiB 的 AllGather 要 25 到 29 µs，而 SM kernel 是 12 到 18 µs。中等消息上对称核仍然更快，CE 要到 128 到 512 MiB 才反超。72 GPU 时 CE 的延迟地板涨到 52 µs，但仍不到 legacy 的 118 µs 的一半——ring 的延迟随 rank 数增长。

跨 NVLink 域时网络成为上限：用流水化 rail 调度，CE 在 4 GiB 达到 503 / 436 GB/s（4 节点 / 8 节点），贴着网卡上界 517 / 450 GB/s，与对称 GIN kernel 的 482 / 430 GB/s 持平，而 legacy 只能到 372 GB/s。

![图 6：六种配置下的 AllGather 总线带宽与延迟（GB200 的 4/16/72 GPU，B200 的 8/32/64 GPU）。曲线分别是 NCCL CE、NCCL STMC、NCCL legacy、NCCLX 与 MSCCL++，色带是 10 次试验的 ±1 标准差。](assets/figure_6.png)

替代库的表现也值得记一笔。NCCLX 基于 CE 的 AllGatherP 在单 NVLink 域的 bulk 尺寸上和 CE 打平，但每次调用要 60 到 239 µs，跨 B200 节点只有 387 / 339 GB/s。MSCCL++ 则是在花 SM：它的节点内核用到 35 个 1024 线程的 CTA，因此在 4 卡 GB200 和跨 B200 节点上拿到最低的小消息延迟，在 4 卡 GB200 的 1 到 64 MiB 区间拿到最高带宽；但每 rank 超过 32 MiB 后它的 NCCL-API 层退到更慢的 full-mesh 算法，72 GPU 时超过 16 MiB 直接没有有效结果。

# 七、重叠基准：到底谁在偷 SM

这一段是全文方法上最讲究的部分。作者不用"一个 GEMM 配一个 AllGather"，因为那些 GEMM 只跑几十微秒、比 AllGather 短得多，启动抖动就决定了两者有没有重叠。他们改成回放整条 GEMM 链，链上每个 GEMM 用生产预训练 trace 里的真实形状、kernel 和 grid，在单台 B200 NVL8 上跑，用 CUPTI 分别测干净 pass 和重叠 pass，按进程、rank、试验、链位置配对，报告四次运行（每次 8 rank × 30 试验）的中位数。

两个工作负载：Qwen3-30B-A3B 的 100 个 MoE GEMM（MXFP8），重叠一个每 rank 144 MiB 的 AllGather；Llama-3-8B 的 32 组 FP8 前向/数据梯度/权重梯度三元组（共 96 个 GEMM），重叠每 rank 26 MiB 的 AllGather。

![图 7：一条 GEMM 链上每个 GEMM 的减速（每根柱是一个 GEMM，取配对观测的中位数）。左列是 Qwen3-30B MoE 配 144 MiB AllGather，右列是 Llama-3-8B 配 26 MiB AllGather；四行分别是 CE、legacy ring 32 CTA、对称核 4 CTA、对称核 32 CTA。](assets/figure_7.png)

用 Qwen 那个 AllGather 时，legacy NCCL 让 GEMM 中位减速 32.9%，对称核在默认 4 CTA 时 6.2%、强制 32 CTA 时 24.0%，CE 只有 3.9%（残余来自访存争用）。用较小的 Llama AllGather 时，CE 让没有任何一个 GEMM 减速超过 0.2%，而 legacy 的中位值是 9.9%。

这里有个容易被忽略的结论：CTA 越多，AllGather 完成得越快，但打到重叠 GEMM 上越重。对称核 4 CTA 到 32 CTA 的对比就摆在那里。所以"通信 kernel 调优"和"重叠友好"是一对矛盾，这也是把通信整个移出 SM 的根本动机。

论文还诚实地指出了这种基准的局限：一个 GEMM 的减速不仅取决于集合通信占多少 SM，还取决于它撞上集合通信的哪个阶段——对称 AllGather 启动所在的那个 GEMM 挨得最狠，稳态阶段便宜得多，同一条链上不同类型的 GEMM 反应也不同。真实训练里每个迭代的对齐关系都在变，还会有多个集合通信和多种 kernel 同时重叠，所以孤立的单 GEMM 减速预测不了端到端效果。

# 八、端到端：FSDP 与 PP

集成到 Megatron-LM 时选了两条已经在上游落地的路径：FSDP 的参数 AllGather，和 PP 的 stage 间传输。FSDP 侧只要把已有的 ncclMemAlloc 池注册成对称窗口，参数 AllGather 就能走零 SM 路径，调度逻辑一行不改；因为 FSDP 是背靠背发 AllGather，论文还扩展 NCCL 把连续的零 SM AllGather 打包进一个 plan、共用一个同步信封，摊薄每次集合通信的 host 发射与完成开销。PP 侧把 stage 间的 ncclSend/ncclRecv 换成 put_signal/wait_signal，每个 stage 往 peer 的接收槽环里写，接收方就地消费对称缓冲。

评测覆盖 12 个 FSDP 配 7 个 PP 配方，从 15B 到 405B 的 dense、MoE、混合模型，跑在 32 或 64 GPU 上。所有对比都在同一批节点上按 arm 轮换顺序成块配对，避免不同节点分配带来的 1% 到 5% 差异。

![图 8：FSDP 步时相对 legacy ring AllGather 的加速（%，配对块的均值与 ±1 标准差）。行按瓶颈分成 host-bound 与 GPU-bound 两组，每个格子的第二行是 15T token 预训练上的估算节省，角标和粗体标出最优 arm。](assets/figure_8.png)

对 legacy ring，CE 在两套系统的 GPU-bound dense 配方上都赢，GB200 上最高 3.5%、B200 上最高 1.9%（唯一的例外 Qwen3-32B-G2 在噪声范围内），因为 ring kernel 在整个参数 AllGather 期间都占着 SM。但对只用几个 CTA 的对称核，画面就复杂了：CE 只在 GB200 的 Llama-70B-G 上明显赢，在 Nemotron-15B-G1 和 MoE 的 DeepSeek-V3-G 上小幅赢，在其他 GPU-bound dense 配方上打平或小赢，而在 host-bound 配方和 Qwen3-235B-G 上输（后者是因为 plan 融合还没覆盖更快的 rail 调度）。

由此提炼出三个条件，而且后一个只在前一个成立时才有意义：

其一，这一步必须是 GPU-bound。 通信 kernel 靠占 SM 拖慢重叠的计算（端到端 profile 里 3% 到 4%），CE 消掉了这个代价但增加 host 侧工作：发一次 CE AllGather 在 GB200 上要 26 到 41 µs，约为发射对称核（11 到 17 µs）的 2 到 3 倍，在 B200 上是 77 到 86 µs 对 5 到 7 µs。这份工作只有在这一步 GPU-bound 时才待在关键路径之外。

其二，消息要够大。 CE 的每次集合通信固定成本更高，单节点延迟地板 25 到 29 µs 对 12 到 18 µs，带宽要到 128 到 512 MiB 才超过对称核。训练里也能看到同样的阈值：GB200 上 240 MiB 以内的 FSDP gather 对对称核打平或输，820 MiB 才赢。

其三，路由要匹配并发流量。 多播和单播的选择取决于竞争流量怎么分布，CE 和对称核都一样。多播是单条流、注入一份拷贝，但以最拥塞目的地为准，所以链路空闲或负载较均匀时（比如 MoE 的专家 all-to-all）它赢；负载集中在少数 peer 上时（GB200 上并发 TP 流量），一条链路的拥塞就会拖住整个 AllGather，而独立的单播拷贝可以各自前进。

最后一条还有延伸：被释放的 SM 只是故事的一部分，kernel 之间的干扰同样重要。并发 all-to-all 下，GB200 上的单播 CE AllGather 被拖慢 1.8 ms，是多播的六倍；B200 上 all-to-all 让 legacy ring 每次 AllGather 最多拖慢 8.2 ms，而 CE 最多 1.3 ms。选通信路径等于同时要算它对计算和对其他集合通信的影响。

![图 9：单边 put 相对双向 Send/Recv 的 PP 步时加速（%），行按流水气泡占比 b 排序。每格第一行是加速，第二行是 15T token 训练的估算节省。b 达到 30% 时有 8% 到 15% 的加速，而两段流水反而变慢。](assets/figure_9.png)

PP 侧单边 put 在两套系统的每个深流水上都赢，最高 14.9%（GB200 上的 Qwen3-Next）。浅流水或高度交织的流水没有收益甚至变差：Llama-70B（b 约 2%）和两段的 Qwen3-32B、Nemotron-15B 都是负的。这里释放的 SM 只贡献 1% 到 2%，主要收益来自去掉 Send/Recv 的会合——流水各段很少同时完成一个 micro-batch（层切分不均、首尾段有 embedding 和 loss、MoE 专家负载不均），用 Send/Recv 时快的那段每次都要等慢的邻居；单边 put 写进预分配槽位就走，只有接收方等，而且只在需要数据时等。收益因此随气泡占比增长。代价是每次 put 的固定成本加上"必须把激活或梯度拷进注册的 staging 缓冲"（Megatron-LM 把它们分配在普通 PyTorch 内存里），所以要求传输次数少而单次大。

论文把步时差异折算成钱：按 CoreWeave 的 on-demand 价格（GB200 每 GPU 小时 10.50 美元、B200 8.60 美元），一个 15T token 的预训练（Llama 3 的预算）上，Qwen3-Next PP 省 2.6M 美元，Llama-405B-G FSDP 省 680k 美元，Llama-70B-G FSDP 省 396k 美元。为了搞清这些效果，光是正文报告的 FSDP 和 PP 运行就烧了约 2800 GPU 小时。

# 九、什么时候不该用

论文自己给了否定清单，这比正面结论更有参考价值。

带归约的集合通信还不行。 AllReduce 和 ReduceScatter 需要对数据做算术，目前的零 SM 模式不支持。而对数据并行训练来说，梯度 AllReduce 恰恰是最重的那个集合通信——论文的端到端评测绕开了它，选的是 FSDP 的 AllGather 和 PP 的点对点。作者提到一条可能的出路：NVLS 能在 NVLink fabric 内部做归约，那就有机会把 AllReduce 也变成零 SM，但这是展望不是结果。

小消息和 host-bound 工作负载会输。 延迟地板高 10 到 15 µs，每次集合通信的 host 发射开销高 2 到 3 倍（B200 上 77 到 86 µs 对 5 到 7 µs）。host-bound 意味着 host 跟不上 GPU，这时多出来的 host 工作直接落在关键路径上。

CUDA graph 更贵。 回放安全协议要额外的 signal 操作，而 graph 捕获在真实训练里几乎是标配。

proxy 路径吃 CPU 线程。 scale-out 同步依赖一个 CPU 线程，占用 host 资源。

CE 数量可能限制高扇出的并发传输。 论文的局限章节明确写了这一点。

better CUDA support 会进一步降低成本。 作者期待的是 CE 侧的支持原子操作的 signal——如果 CUDA 将来提供，4.1 节那两步写就能合成一步。

# 十、批判性评估

几点需要读者自己打折扣的地方。

"零 SM"是有边界的。 它严格指不启动 kernel、不占 SM 资源，但代价被转移到了 host 和拷贝引擎上。对 GPU-bound 的训练步这是净赚，对 host-bound 的推理服务或小消息 RPC 就是净亏。论文的标题是"systematic guide"而不是"faster NCCL"，这个定位是准确的。

基线选择对结论影响很大。 论文最亮眼的对比是"相对 legacy ring 提速 3.5%"，但 NCCL 的默认调优器在多数场景已经会选对称核，而对对称核 CE 只是"打平或小赢"。真正能拿到多少，取决于你的训练配方落在图 8 的哪一格。作者没有回避这一点，甚至专门解释了 Qwen3-235B-G 上为什么会输。

金额估算是外推。 2.6M 美元来自"步时加速比 × 15T token × on-demand 单价"，假设了价格不变、集群规模与配方可比、以及加速比在全程保持不变。论文自己也加了免责声明："这不是完整的部署成本模型"。

两个平台都是 NVIDIA，且都是最新一代。 跨厂商可移植性只有论证没有实测：作者指出 AMD HIP 提供流内存操作、peer access 和批量异步拷贝，设计上成立，但没有在 MI300 上跑过。

实验基线带着未发布特性。所有实验基于 NCCL 2.32.3 加上若干未发布功能（比如 §III-D2 的流水化 rail 调度），artifact 仓库里给了 patch。这意味着复现要打补丁，而不是装个新版就够。另外 HOCCL 是同期工作、无公开源码，论文明确说不做对比——这在文献对比上留了一个洞。

一个平台的坑被写进了方法学。 作者发现 GB200 上 host 侧内存 unmap 会等 GPU 地址转换失效，缓冲区映射到 peer GPU 且有 NVLink 流量在飞时等待长得离谱，于是用了一个预加载的 allocator shim 把 Python 解释器的内存 arena 改走 C 库的 malloc/free，靠复用 arena 避免 unmap。这个 shim 在所有 arm 上都开着，所以不偏袒任何一方，但它本身说明"零 SM"这套设计对 host 侧软件栈的细节极度敏感。论文称之为临时方案，永久修复还在做。

# 十一、对工程实践的启示

第一，overlap 优化应该先看资源占用，再看 kernel 效率。 如果你的通信 kernel 占着 32 个 SM 而 GEMM 需要 148 个，那么通信 kernel 内部的算法优化最多只能缩短它占用 SM 的时间，不能消除"占用"这件事本身。CE 路径的 3.9% 残余减速来自访存争用，这是物理下限，比任何 kernel 调优都低。

第二，判断能否上零 SM，按三条顺序过筛。 这一步是否 GPU-bound（host 有足够的提前量）；消息是否足够大（GB200 上经验阈值在几百 MiB 量级，跨节点则以网卡带宽为界）；并发流量的分布是否和多播/单播的选择匹配。三条里任何一条不成立，收益就可能变负。

第三，设计自己的零 SM 通信时，先把同步原语想清楚。 论文踩过的三个硬约束值得抄进设计文档：流内存操作不能写远端 GPU 内存；CE 拷贝没有原子操作；host 侧 pageable 内存做拷贝源会强制 CPU-GPU 同步。这三点合起来就解释了"为什么发布一个序列号要两步"这个看起来多余的细节。

第四，CUDA graph 是隐形陷阱。 任何基于"host 每次给新期望值"的同步方案，在 graph 捕获后都会失效。要么实现回放安全的标志协议（多几个操作），要么在 graph 场景下退回 kernel 路径。

第五，批量化是这类设计的生命线。 每次 CE 集合通信的 host 发射成本在 26 到 86 µs，和消息大小基本无关。cudaMemcpyBatchAsync、cuStreamBatchMemOp、以及把连续 AllGather 打包进一个 plan 共用同步信封，都是同一个思路：把固定成本摊到更多字节上。这也解释了为什么 FSDP（背靠背 AllGather）比 PP（大量小传输）更容易吃到收益。

第六，通信库的选择正在从"哪个 kernel 快"变成"哪个不占资源"。 这篇论文和它对比的一串工作（NCCLX、VCCL、MSCCL++、HOCCL、ConCCL、DMA-Latte）都在同一个方向上：把数据搬运从 SM 卸到 DMA 引擎。分歧只在同步怎么做、跨节点怎么接。对做集群系统的人来说，接下来要盯的不是 kernel 的 TFLOPS，而是拷贝引擎的并发数、网卡的 ordered put-with-signal 能力、以及 host 侧发射路径的延迟。



Q&A
1. CTA 是什么

2. 这段描述：“GPU 集群是两级结构。scale-up 域内的 GPU 内存互相 load/store 可达（NVLink + NVSwitch，或 PCIe peer access），Blackwell 上 NVLink5 给到每 GPU 1.8 TB/s（单向 900 GB/s）；scale-out 网络用支持 RDMA 的网卡把各个 scale-up 域连起来，当前 DGX 每节点最多 8 块 400 Gb/s 的 IB 或 RoCE 网卡。”