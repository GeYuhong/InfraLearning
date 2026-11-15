# Lance 技术分享

# 背景

- 数据规模

  - 多模态数据，单个图片在数百 KB 量级，数据总规模 PB 级

  - 意味着数据几乎一定存储在廉价的 Object Store 上

- 数据类型

  - 传统列存格式（如 Parquet）在面对多模态数据类型时的不适应

    - 非结构化二进制 Blob 带来严重的读放大

    - 缺乏 向量 等原生类型支持

- 数据访问

  - 要求高吞吐的顺序扫描和随机点查需求兼顾

- 数据集版本管理

  - 支持数据集版本管理，维护确定性的数据版本 for 训练

  - Append / Update / Delete 增量更新，避免全量重写

  - 版本回溯 Time Travel

# Data Lakehouse Stack

> Lance is a lakehouse format defined as a stack of interoperating specifications, rather than as a single file format or metadata layout. The storage-facing layers cover **files, tables, indices, and catalogs**. A unified namespace interface sits above those layers and gives engines a consistent way to work with Lance tables across catalog implementations.

这里的 Lance 指的是**一套分层组织、相互配合的 lakehouse 规范**。它既规定单个数据文件内部怎么存，也规定多个文件如何组成一张表、索引如何组织，以及表如何被管理和发现。因此，理解 Lance 时，需要同时看到文件内部的存储结构和文件之上的表管理机制。

各部分的职责可以这样理解：

- **File format：一个文件内部怎么存。** 规定数据和元数据在文件中的布局，以及数据的编码、压缩方式。

- **Table format：多个文件怎样组成并维护一张表。** 规定哪些数据文件属于表的某个版本，以及追加、更新、删除数据时，数据文件和元数据应如何变化。表格式本质上是一套协议，Apache Iceberg、Apache Paimon 也属于这一类。后文的 Manifest、Fragment、版本和事务，都是理解 Lance 表管理机制的关键。

- **Indices：怎样借助索引更快地找到数据。** 规定标量索引、向量索引等结构如何保存，以及它们与表中数据的关联，让查询可以利用索引缩小需要读取和计算的数据范围。

- **Catalog spec / service：有哪些表、这些表在哪里。** Catalog 是管理表名称、位置等信息的元数据管理组件，提供表的管理和发现能力；具体服务还可以提供权限控制。这里的“目录”指元数据目录，不是普通文件夹。

这些层之上还有一个**统一的命名空间接口（namespace interface）**，为列出表、按名称查找表、获取表的位置等操作提供统一约定。不同的 catalog 可以采用不同的实现，只要通过该接口接入，计算引擎就能以一致的方式发现和定位 Lance 表。

**Compute engine（计算引擎）负责实际的查询和数据处理。** 例如，引擎可以先通过命名空间接口找到一张表，再根据表的元数据确定要读取的文件和可用索引，按文件格式解析数据，最后使用 CPU / GPU 执行计算。这样，表的查找、数据的组织和实际计算就通过各层规范连接起来。

![Lance 技术分享图 01](assets/lance_01.png)

## 图解：各层职责与 Lance 的位置

这张图主要说明两件事：**一套 lakehouse 系统由哪些部分组成，以及 Lance 在其中覆盖了哪些部分。** 可以从下往上看：

| 图中的层次 | 它负责什么 | 图中的例子 |
|---|---|---|
| **Object Store** | 保存实际的数据文件 | S3、MinIO 等存储系统 |
| **File Format** | 规定一个文件内部如何组织数据 | Parquet、Avro、ORC |
| **Table Format** | 规定多个文件如何组成一张表，以及如何更新和管理版本 | Iceberg、Delta Lake、Paimon |
| **Catalog Spec** | 规定查询、管理表信息时使用的接口或协议 | Hive Metastore Thrift、Iceberg REST Catalog 等规范 |
| **Catalog Services** | 实际管理“有哪些表、表在哪里”等信息 | Hive Metastore、AWS Glue 等 |
| **Catalog Clients** | 提供供程序调用的客户端库，让引擎能够访问 catalog | 图中突出的是 Lance Namespace SDK |
| **Compute Engines** | 读取数据，执行查询、分析、训练等计算 | Spark、DuckDB、PyTorch、LanceDB 等 |

例如，一张采用 Lance 格式的图片数据表可以这样对应这些层：**文件保存在 S3 上，文件内部按照 Lance 文件格式编码，多个文件按照 Lance 表格式组成一张表，catalog 记录这张表的名称和位置，计算引擎找到它后读取数据。**

**右侧的大框强调 Lance 同时覆盖了多个层次。** 框里列出了 Lance File Format、Table Format、Index Formats，以及 Directory Catalog Format 和 REST Catalog Spec。Lance 的规范既涉及文件内部怎么存，也涉及表和索引怎么组织、表怎么被管理，这就是英文原文所说的“一组相互协作的规范”。

**统一命名空间接口在图中的客户端入口，是靠上的 `Lance Namespace Client SDKs` 那一行。** Python、Java、Rust 等语言的程序可以使用这些 SDK，通过统一约定查找和管理表。具体 catalog 的差异由对应实现处理，因此引擎可以沿用同一种调用方式。

**最上面红箭头指向的 LanceDB，与右侧的 Lance Lakehouse Format 属于不同层次。** LanceDB 是使用 Lance 的数据库产品，在图中属于计算引擎这一层；Lance 则提供底层的数据格式和相关规范。

同一行里的各个 logo 是该层的技术举例，不是要求全部安装，也不表示任意两个组件都已经支持直接组合使用。图中展示的是职责分层；读取数据时，引擎可以先通过 catalog 找到表，再通过 Lance 的读取组件访问存储中的文件。

# Lance File Format

## 列式存储与 Parquet

Parquet 格式原本是⼤数据时代(2013年) 为 OLAP 场景设计的**⾏列混合**存储格式。 当时的历史背景是⽤低廉的存储(HDD)来尽量提⾼数据分析场景的 scan column 吞吐；这意味着：

- 批式顺序读

- 尽可能高的压缩率，来减小 IO 开销

Parquet 的内部数据结构包括三层：

- Row Group 先水平切分为行组，e.g.每个组1000行；通常100MB+

- Column Chunk 再纵向切分为列块

- Page 再切分为 Page，作为压缩编码单位

那么看起来似乎每次随机读至少读出并解压 1 个 Page，然而由于一些历史原因（Page Index 可选**，**很多写入器默认不写），实际上 Parquet 的随机点查常劣化到 O(row group)。

![Lance 技术分享图 02](assets/lance_02.png)

![Lance 技术分享图 03](assets/lance_03.png)

该格式带来的问题：

- 随机点查的读放大

  - 内存开销大：每次读取最少一个 row group / page size。多模态数据通常设置为 32M 一个 row_group，在数据源较多的情况下，多模态训练一个 worker 几十上百 g 的内存开销很常见

  - 启动速度：每次启动都需要额外访问很多数据，导致性能不佳

- 访问方式受限：**顺序访问**，实践中基于 Parquet 的 shuffle 只能到 row group 级别，随机粒度不理想

- 缺乏原生的多模态支持

总结：parquet 格式并不是为机器学习场景设计的理想的样本存储格式。已经无法满足机器学习场景的数据访问需求。

## Motivations

- 改善随机点查性能，减少读放大

- 支持更灵活的编码格式

- 更灵活的元数据

## File Structure

> Lance 文件格式没有类型系统和 schema 的概念。从文件格式的角度看，所有数据都是任意的字节缓冲区，外加一段可扩展的元数据来描述它。

> Lance File Format 划分为两层：
>
> - File Structure 层负责文件的物理布局，将文件划分为一些 Byte Fragment 以及他们的 metadata ，它不掌握任何数据的 schema、类型、语义等信息
>
> - Encoding Layer 是 File Structure 上的编码规范，具体的解释、解析各个 Byte Fragment 的含义，映射到 Arrow 格式，最终还原为内存 data object。

![Lance 技术分享图 04](assets/lance_04.png)

### 图解：文件布局与读取顺序

这张图说明的是：**一个 Lance 数据文件内部怎样组织，以及读取器怎样从文件里找到需要的数据。** 从左到右对应文件开头到文件末尾，简化为四个区域：

| 图中的区域 | 保存什么 | 作用 |
|---|---|---|
| **Pages**（蓝色） | 实际的数据，按页组织 | 保存表中的数据内容；一个 Page 可以包含多个数据缓冲区 |
| **Column Descriptors**（粉色） | 各列的数据描述，例如有哪些 Page、数据在哪里、采用什么编码 | 告诉读取器“这列的数据怎么找、找到后怎么解码” |
| **Offset Arrays**（黄色） | 各列描述信息在文件中的位置和长度 | 告诉读取器“某一列的 Column Descriptor 在哪里” |
| **Footer**（绿色） | 固定大小的文件尾部信息，包括定位元数据所需的信息 | 作为读取整个文件结构的入口 |

图上方的箭头表示“这里保存了找到另一部分所需的位置信息”。这里的“指向”通过文件内的字节偏移量来实现，不是内存指针。因此，虽然文件布局是从左到右画的，**读取器寻找数据的逻辑方向通常是从右往左：**

```text
Footer
  → Offset Arrays
    → 目标列的 Column Descriptor
      → 目标 Page 中的数据
```

例如，文件中有 `name`、`age`、`image` 三列，现在只想读取 `age` 列的一部分数据。假设读取器已根据字段定义（schema）确定了 `age` 对应的列编号，后续定位过程是：

1. **先读文件末尾的 Footer。** 它的大小固定，知道文件总大小后，就能直接定位，不需要从文件开头搜索。
2. **根据 Footer 找到 Offset Arrays。** 从中查到 `age` 列的描述信息位于哪里。
3. **读取 `age` 的 Column Descriptor。** 确定所需数据在哪些 Page、对应缓冲区的位置，以及解码方式。
4. **读取相应的数据并解码。** 这样就可以跳过不需要的 `name`、`image` 列的数据。

这套布局的作用是：**先读取较少的定位信息，再按需读取数据，避免为了找到某一列而扫描整个文件。** 对对象存储而言，知道字节位置和长度后，也可以请求读取文件中的相应范围。

这是一张简化示意图，后文的 **Column Metadatas** 对应这里的 **Column Descriptors**。保存 schema 等信息的全局缓冲区没有在这张图里单独展开，下面的详细布局会补充这些结构。

### 文件区域的详细结构

![Lance 技术分享图 05](assets/lance_05.png)

这张图把第四张图中的大块进一步拆开，重点说明：**不同列的数据页可以独立组织、交错存放，读取时依靠元数据找到它们；另外，一些数据可以放在页外，供页或列引用。**

| 图中的部分 | 代表什么 | 怎么理解 |
|---|---|---|
| 左侧 **Data Pages** 中的一组组圆角框 | 数据页（Page） | 一列的数据可以分成多个 Page 保存 |
| Page 内部的蓝色、粉色细块 | 数据缓冲区（Buffer） | 真正保存字节的区域；一个 Page 可以由多个 Buffer 组成，图中不同颜色用于区分不同列 |
| 文件中散布的黑色网格细块 | 页外的缓冲区（External Buffers） | 可以保存 schema、列级字典、大块二进制数据等 |
| 右侧 **Column Metadata** | 按列组织的元数据 | 记录各列有哪些 Page、Buffer 在哪里，以及如何解码 |
| 最右侧 **Footer** 区域 | 文件尾部的定位信息 | 帮助读取器找到列元数据和全局缓冲区 |

**各列可以独立划分 Page，不需要统一的 Row Group 边界。** 假设一张表有 10 万行，包含 `age` 和 `image` 两列：

- `age` 每行只占很少的字节，可能用少量 Page 就能保存。
- `image` 每行的数据量大得多，可能需要很多 Page。

两列仍然对应同样的 10 万行，但 **Page 数量和每个 Page 覆盖的行数可以不同**。图中“不同列可以有不同数量的 Page”“更宽的列有更多 Page”，表达的就是这个意思。这里的“宽”，指每行在这一列上占用的字节多。

这些 Page 在文件里也不必按列集中摆放。图中蓝色 Page 之间插入了粉色 Page，表示**不同列的 Page 可以交错写入**。读取器根据元数据中的位置找到它们，不依赖“同一列的数据必须连续存放”。不同 Page 也可以按需要采用不同编码。

**按列读取时，连列元数据也可以按需读取。** 图右上角的 “Metadata table points to column metadata blocks allowing for true column projection” 指的是：元数据位置表分别指向各列的元数据块，允许读取器只选择需要的列。这里的 column projection 就是“只选取需要的列”。

例如，只需要 `age` 列时，读取器可以通过尾部的定位信息找到 `age` 的 Column Metadata，再找到相应的数据 Buffer。格式允许它按需取得这列的描述信息和数据，不要求为了找到 `age`，先加载所有列的描述信息和数据内容。

**有些信息适合放在 Page 之外单独保存，由页或列引用：**

- **Schema：**描述有哪些字段、字段是什么类型。
- **列级字典：**一列中的多个 Page 可以引用同一份字典，避免重复保存。
- **大块二进制数据：**可以单独放置，由相应的页或列记录如何找到它。

这里的 **external** 指“放在 Page 自身的数据块之外”。**这些缓冲区仍然可以位于同一个 Lance 文件中**，图中的黑色网格块就是这样画的；不能仅凭 external 就理解为另一个文件或远程服务。全局缓冲区还可以通过文件尾部的索引找到。

对应上图，文件各区域的具体内容如下：

- Global Buffers Offset Table

  - 指向一些全局用的 Buffer，每个全局 buffer 一对 (offset, size)

  - 这里第一个 Buffer 一定是 protobuf 的文件 Schema ( FileDescriptor ）

- Data Pages

  - DataPages 由 Data Buffers 组成，一个 Page 可以由多个 Data Buffer 组成。每个 Buffer 按 64B 对齐

  - Page 允许乱序出现在文件中，不需要每个 Column 的 Page 连续存储，写入时各个列各自维护一个内存桶，（cache_bytes_per_column，默认 8 MiB，按未编码大小计），桶满即落 1 个 Page；

- Global Buffers

  - 数量不固定

  - 其中的第 1 个一定是 lance.file.v2.FileDescriptor（**schema** + 总行数），物理上写在所有 Page 之后、Column Metadatas 之前

- Column Metadatas

  - 每列一条，存该列所有 Page 的元信息：Buffer 的 [(offset, size)]、(priority 首行号, length) 行信息和 **Encoding 信息**；

```plaintext
Column Metadatas
│
├─ Column 0 Metadata
│  │
│  ├─ encoding                 ← 列级编码描述
│  │
│  ├─ pages[0]                 ← 第 0 页的描述
│  │  ├─ buffer_offsets[]      ← 这页各 buffer 的文件位置
│  │  ├─ buffer_sizes[]        ← 这页各 buffer 的大小
│  │  ├─ length                ← 这页的逻辑长度
│  │  ├─ encoding              ← 页的 encoding
│  │  └─ priority
...
```

  - 以及列级别的 buffer 与 encoding

- Column Metadata Offset Table

  - 每列一对 (offset, size)，指向该列的 Column Metadata

- Footer（40B）

  - 包含指向上述 Column Metadatas、Column Metadata Offset Table、Global Buffers Offset Table 三个元数据 Buffer

  - 总列数、版本号（u16 + u16）、Magic Code "LANC"等

> 第五张图把两个 Offset Table 等定位结构也概括进了右侧的 Footer 区域；第四张图则把 Offset Arrays 单独画了出来。因此，第五张图中的 Footer 区域不能直接等同于上述固定 40B 的 Footer。两张图的划分粒度不同，表达的定位关系是一致的；第五张图中的 Column Metadata 对应第四张图中的 Column Descriptors。

```plaintext
// Note: the number of buffers (BN) is independent of the number of columns (CN)
//       and pages.
//
//       Buffers often need to be aligned.  64-byte alignment is common when
//       working with SIMD operations.  4096-byte alignment is common when
//       working with direct I/O.  In order to ensure these buffers are aligned
//       writers may need to insert padding before the buffers.
//
//       If direct I/O is required then most (but not all) fields described
//       below must be sector aligned.  We have marked these fields with an
//       asterisk for clarity.  Readers should assume there will be optional
//       padding inserted before these fields.
//
//       All footer fields are unsigned integers written with little endian
//       byte order.
//
// ├──────────────────────────────────┤
// | Data Pages                       |
// |   Data Buffer 0*                 |
// |   ...                            |
// |   Data Buffer BN*                |
// ├──────────────────────────────────┤
// | Column Metadatas                 |
// | |A| Column 0 Metadata*           |
// |     Column 1 Metadata*           |
// |     ...                          |
// |     Column CN Metadata*          |
// ├──────────────────────────────────┤
// | Column Metadata Offset Table     |
// | |B| Column 0 Metadata Position*  |
// |     Column 0 Metadata Size       |
// |     ...                          |
// |     Column CN Metadata Position  |
// |     Column CN Metadata Size      |
// ├──────────────────────────────────┤
// | Global Buffers Offset Table      |
// | |C| Global Buffer 0 Position*    |
// |     Global Buffer 0 Size         |
// |     ...                          |
// |     Global Buffer GN Position    |
// |     Global Buffer GN Size        |
// ├──────────────────────────────────┤
// | Footer                           |
// | A u64: Offset to column meta 0   |
// | B u64: Offset to CMO table       |
// | C u64: Offset to GBO table       |
// |   u32: Number of global bufs     |
// |   u32: Number of columns         |
// |   u16: Major version             |
// |   u16: Minor version             |
// |   "LANC"                         |
// ├──────────────────────────────────┤
//
// File Layout-End

```

---

来讨论一些设计决策：

1. 无 Row Group

> Picking a good row group size is impossible when a file has a wide column.

Parquet Row Group 的本质是行列混合，先按行切开，再按列切开，意味着所有列共用同一个切分边界。第 k 个 RowGroup 里，id 列和 embedding 列覆盖同一批行。那么 Row Group 切的太大或者太小都会带来问题，尤其是读取的时候小碎 io 多导致慢的场景。

![Lance 技术分享图 06](assets/lance_06.png)

这对应的是 Lance 的 Out-of-Order Page 、Page Size 接近：

![Lance Page 布局流程图](assets/lance_07.png)

2. 元数据设计

> In Parquet, an encoding can only control what goes into the data page. This means that **encodings have no access to the column or file metadata**. For example, consider dictionary encoding, where we know the dictionary will be constant throughout a column. We would ideally like to put the dictionary in the column metadata but we are instead forced to put it into every single row group. Another use case is skip tables for run length encoded columns. If we can put these in the column metadata then we can trade slightly larger metadata for much faster point lookups into RLE encoded columns.

![Lance 技术分享图 08](assets/lance_08.png)

在 Parquet 中，一种编码只能控制数据页内部的内容；它不能自由使用列级或文件级元数据来保存自己的编码信息，字典编码的 Dictionary 按 row group 重复；点查某一行也需要读出所在 row group 的整张字典。

Lance 的 Column Metadata 从 Footer 拆分开来了，允许 Metadata 内容更多一些，提供了优化空间把更多信息抽取到 Column Metadata 里面，也不再需要 Data Page 自描述，例如把 Dictionary 放到 Column Metadata 上。Lance 甚至允许字典跨多列共享，放到 Global Buffers 上。

## Encoding Layer

- 基本的编码方式

  - Plain 直接存

  - Bitpacking 省略高位，如 int 型实际数据最大的到 7 为止，那么只需要 3 位

  - Dictionary 字典，维护一个字典，如 1 -> 北京，2 -> 上海，适合较多重复的值

  - RLE(Run Length Encoding) 连续重复段记录 (值, 次数)，如[2,2,2,1] -> [(2,3), (1,1)]

  - General 通用压缩，支持对任意一段字节进行压缩，提供不同的压缩等级，经典的如 zstd

一些和 Lance 编码相关的直觉：

- 随机点查友好

  - 通用压缩往往将数据块整体压缩（如 Zstd/Gzip Block）。要读第 1000 行，必须将整块解压，引发巨大的读放大。

  - Lance 优先选择支持随机访问的编码（如 Bitpacking、RLE + Skip Table），或者将元数据（如 Index/Offsets）提升到 Column Metadata 中。在解码时， Lance 能够**只读取并解压包含目标 Row ID 的若干字节**。

  - 对对象存储来说，网络延迟等开销往往高于纯粹的 IO 延迟，因此每次适当多读一点字节，有时可以换取少发一次请求。适当合并一些 IO 请求可以降低开销。

# Lance Table Format

表格式（典型的如 Apache Iceberg、Apache Paimon）本质是一种协议，描述了表的基本操作（添加行、删除行等）是如何进行的。它告诉我们 Data File 如何变化、需要记录哪些 MetaData File、需要哪些额外的结构（例如 Delete File）等等。

## Table Format for AI Workloads

- Table Format 要解决的基本问题

  - 存储层（OSS 或 HDFS）上的哪些文件属于这张表

  - 表的 Schema 是什么，如何支持 Schema 的 Evolution 演进

  - 原子地完成读写

  - 维护确定的数据版本，支持回溯到某一个版本的数据

- Table Format for AI Workloads

  - 兼顾列式扫描和随机点查

  - 频繁加列，如计算所有行的某个新特征值，作为新的一列

  - 大小混合的数据，兼顾大对象吞吐与小对象开销

  - 支持向量相似度检索

- Lance 文件在 OSS 上的实际布局

```plaintext
items.lance/
├── _versions/
│   ├── 18446744073709551614.manifest    # 版本 1
│   ├── 18446744073709551613.manifest    # 版本 2
│   └── 18446744073709551612.manifest    # 版本 3
├── data/
│   ├── <file-A>.lance                  # 列式数据文件
│   ├── <file-B>.lance
│   └── <file-C>.lance
├── _deletions/
│   └── <fragment>-<read_version>-<id>.arrow
│                                      # 或 .bin，记录被删除行的位置
├── _indices/
│   └── <index-uuid>/
│       └── ...                        # 具体文件由索引类型决定
└── _transactions/
    ├── 0-<uuid>.txn
    ├── 1-<uuid>.txn
    └── 2-<uuid>.txn                    # 操作及事务协调信息
```

## Manifest

Lance 表在**某个 Snapshot 下**的完整清单目录。Lance 的 Manifest 本身是不可变的，任何对数据的写入、删除、索引构建都会生成一份新的 Manifest。

  - **表 Schema** ：有哪些列、每列的字段类型（如 vector(1536)、string）。

  - **Fragments**：当前 Snapshot 包含了哪几个 Fragment。

  - Version：Snapshot version number.

  - **索引信息**：绑定的向量索引（如 IVF-PQ）或标量索引的位置。

  - 事务信息：产生这个版本的那次事务的描述。

![Lance 技术分享图 09](assets/lance_09.png)

```prolog
message Manifest {
  // All fields of the dataset, including the nested fields.
  repeated lance.file.Field fields = 1;

  // Schema metadata.
  map<string, bytes> schema_metadata = 5;

  // Fragments of the dataset.
  repeated DataFragment fragments = 2;

  // Snapshot version number.
  uint64 version = 3;

  /* The file position of the version auxiliary data.
   *  * It is not inheritable between versions.
   *  * It is not loaded by default during query.
   */
  uint64 version_aux_data = 4;

  message WriterVersion {
    // The name of the library that created this file.
    string library = 1;
    /* The version of the library that created this file. Because we cannot assume
     * that the library is semantically versioned, this is a string. However, if it
     * is semantically versioned, it should be a valid semver string without any 'v'
     * prefix. For example: `2.0.0`, `2.0.0-rc.1`.
     *
     * For forward compatibility with older readers, when writing new manifests this
     * field should contain only the core version (major.minor.patch) without any
     * prerelease or build metadata. The prerelease/build info should be stored in
     * the separate prerelease and build_metadata fields instead.
     */
    string version = 2;
    /* Optional semver prerelease identifier.
     *
     * This field stores the prerelease portion of a semantic version separately
     * from the core version number. For example, if the full version is "2.0.0-rc.1",
     * the version field would contain "2.0.0" and prerelease would contain "rc.1".
     *
     * This separation ensures forward compatibility: older readers can parse the
     * clean version field without errors, while newer readers can reconstruct the
     * full semantic version by combining version, prerelease, and build_metadata.
     *
     * If absent, the version field is used as-is.
     */
    optional string prerelease = 3;
    /* Optional semver build metadata.
     *
     * This field stores the build metadata portion of a semantic version separately
     * from the core version number. For example, if the full version is
     * "2.0.0-rc.1+build.123", the version field would contain "2.0.0", prerelease
     * would contain "rc.1", and build_metadata would contain "build.123".
     *
     * If absent, no build metadata is present.
     */
    optional string build_metadata = 4;
  }

  /* The version of the writer that created this file.
   *
   * This information may be used to detect whether the file may have known bugs
   * associated with that writer.
   */
  WriterVersion writer_version = 13;

  // If present, the file position of the index metadata.
  optional uint64 index_section = 6;

  // Version creation Timestamp, UTC timezone
  google.protobuf.Timestamp timestamp = 7;

  // Optional version tag
  string tag = 8;

  /* Feature flags for readers.
   *
   * A bitmap of flags that indicate which features are required to be able to
   * read the table. If a reader does not recognize a flag that is set, it
   * should not attempt to read the dataset.
   *
   * Known flags:
   * * 1 << 0: deletion files are present
   * * 1 << 1: row ids are stable and stored as part of the fragment metadata.
   * * 1 << 2: use v2 format (deprecated)
   * * 1 << 3: table config is present
   * * 1 << 4: dataset uses multiple base paths
   * * 1 << 5: transaction file writes are disabled
   * * 1 << 6: data overlay files are present (see DataOverlayFile). Readers that do
   *   not understand overlays must refuse the dataset, since ignoring an overlay
   *   would silently return stale base values.
   * * 1 << 7: some index declares covering columns, so IndexMetadata.fields means
   *   the keyed columns followed by the carried ones named in covering_fields (see
   *   IndexMetadata). Readers that do not understand it must refuse the dataset,
   *   since selecting an index by membership of fields would answer a query on a
   *   merely-carried column with an index keyed on a different column. Writers must
   *   refuse it too: one that treats every entry of fields as keyed would maintain
   *   the index against the wrong dependency set.
   * * 1 << 8: the dataset may reference recognized V2 data files with different
   *   exact versions. Readers and writers must use each DataFile's version
   *   instead of treating data_format.version as a snapshot-wide identity.
   *   This bit is paired in the reader and writer feature words and is one-way.
   */
  uint64 reader_feature_flags = 9;

  /* Feature flags for writers.
   *
   * A bitmap of flags that indicate which features must be used when writing to the
   * dataset. If a writer does not recognize a flag that is set, it should not attempt to
   * write to the dataset.
   *
   * The flag identities are the same as for reader_feature_flags, but the values of
   * reader_feature_flags and writer_feature_flags are not required to be identical.
   */
  uint64 writer_feature_flags = 10;

  /* The highest fragment ID that has been used so far.
   *
   * This ID is not guaranteed to be present in the current version, but it may
   * have been used in previous versions.
   *
   * For a single fragment, will be zero. For no fragments, will be absent.
   */
  optional uint32 max_fragment_id = 11;

  /* Path to the transaction file, relative to `{root}/_transactions`. The file at that
   * location contains a wire-format serialized Transaction message representing the
   * transaction that created this version.
   *
   * This string field "transaction_file" may be empty if no transaction file was written.
   *
   * The path format is "{read_version}-{uuid}.txn" where {read_version} is the version of
   * the table the transaction read from (serialized to decimal with no padding digits),
   * and {uuid} is a hyphen-separated UUID.
   */
  string transaction_file = 12;

  /* The file position of the transaction content. None if transaction is empty
   * This transaction content begins with the transaction content length as u32
   * If the transaction proto message has a length of `len`, the message ends at `len` + 4
   */
  optional uint64 transaction_section = 21;

  /* The next unused row id. If zero, then the table does not have any rows.
   *
   * This is only used if the "stable_row_ids" feature flag is set.
   */
  uint64 next_row_id = 14;

  message DataStorageFormat {
    // The format of the data files (e.g. "lance")
    string file_format = 1;
    /* The default format version used when writing data files. Write operations
     * that do not select an exact version use this value. This setting does not
     * constrain index or other file types. The version syntax is defined by
     * file_format and is not required to follow semver.
     *
     * Unless the mixed data-file-version capability is set, every referenced
     * data file must use this version. When the capability is set, referenced
     * data files may use other recognized exact V2 versions, and each DataFile's
     * version is authoritative for decoding.
     */
    string version = 2;
  }

  /* The data storage format
   *
   * This specifies what format is used to store the data files.
   */
  DataStorageFormat data_format = 15;

  /* Table config.
   *
   * Keys with the prefix "lance." are reserved for the Lance library. Other
   * libraries may wish to similarly prefix their configuration keys
   * appropriately.
   */
  map<string, string> config = 16;

  /* Metadata associated with the table.
   *
   * This is a key-value map that can be used to store arbitrary metadata
   * associated with the table.
   *
   * This is different than configuration, which is used to tell libraries how
   * to read, write, or manage the table.
   *
   * This is different than schema metadata, which is used to describe the
   * data itself and is attached to the output schema of scans.
   */
  map<string, string> table_metadata = 19;

  // Field number 17 (`blob_dataset_version`) was used for a secondary blob dataset.
  reserved 17;
  reserved "blob_dataset_version";

  /* The base paths of data files.
   *
   * This is used to determine the base path of a data file. In common cases data file paths are under current dataset base path.
   * But for shallow cloning, importing file and other multi-tier storage cases, the actual data files could be outside of the current dataset.
   * This field is used with the `base_id` in `lance.file.File` and `lance.file.DeletionFile`.
   *
   * For example, if we have a dataset with base path `s3://bucket/dataset`, we have a DataFile with base_id 0, we get the actual data file path by:
   * base_paths[id = 0] + /data/ + file.path
   * the key(a.k.a index) starts from 0, increased by 1 for each new base path.
   */
  repeated BasePath base_paths = 18;

  // The branch of the dataset. None means main branch.
  optional string branch = 20;

}

```

### Fragment

按行水平切分，每个 Fragment 包含几万到几十万行数据，**按列分别存在不同的 Data File** 中。这样做直观的好处：

  - 快速的追加写入：添加一批行只需打包成一个新的 Fragment 即可

  - 支持并行读写不同的 Fragment

  - 局部维护（Compaction、重建向量索引 Reindex）可以以 Fragment 为粒度进行

  - Soft Delete：删除时添加一个 Deletion File 即可，标记被删除的 row offset

![Lance 技术分享图 10](assets/lance_10.png)

## Versions

- manifest 命名：{u64::MAX - version:020}.manifest，逆字典序排列，LIST 会自动获取到版本最新（字典序最小）的 manifest。

## Transaction

Transaction 描述“我基于什么状态，做了什么修改”。基于这些修改的具体内容来进行冲突检测，和保证写入的事务性。

Lance Table 的事务保证 可以理解为 **Manifest File 写入的原子性 + 基于乐观并发的冲突检测** 来实现。

- Manifest File 写入的原子性 由 OSS 的条件写入能力（put-if-not-exists）保证

- 乐观并发：每个读者希望写入时，先**准备本次写入的 Data File**，再**尝试写入**包含最新版本 Data File 的 Manifest 文件，如果发现冲突则尝试 rebase 和重试写入。

> When concurrent writers conflict, the system **loads transaction files to detect conflicts and attempts to rebase the transaction if possible.** If the atomic commit fails, the process retries with updated transaction state.
>
> 当并发写入者发生冲突时，系统会加载事务文件以检测冲突，并在可能的情况下尝试对事务进行变基。如果原子提交失败，进程会带着更新后的事务状态进行重试。

- 事务类型：Append、Delete、Overwrite、CreateIndex...

Lance Table Format 提供了 10+ 种不同的事务类型，并且规定了事务类型之间的兼容性，以 Append 为例：

![Lance 技术分享图 11](assets/lance_11.png)

- 当并发事务尝试对同一读取版本提交时，基于不同操作的兼容性关系，冲突解决存在三种可能的结果：

  - Rebasable：简单调整，Rebase 解决冲突即可

  - Retryable：需重试（重新读取当前最新版本，写入新的 Data File 和 Manifest）

  - Incompatible：不兼容，写入的前提已经不存在

![Lance 技术分享图 12](assets/lance_12.png)

## Data Evolution

> This fragment design enables a new concept called data evolution, which means efficient schema evolution (add column, update column, drop column) with backfill.
>
> 这种 fragment 设计催生了一个名为 data evolution 的新概念，它指的是高效的模式演进（新增列、更新列、删除列）并附带回填。

Data Evolution 是 Lance 自创的概念，大致就是为了突出 Lance 的加列并且回填的能力，所以 Lance 不仅能 Schema Evolution，并且具备回填能力。先简单介绍一下 Schema Evolution：

**Schema Evolution 是指在不破坏现有历史数据**且**无需 Rewrite 海量底层文件**的前提下，灵活地修改表 Schema 的能力。最常见的 Schema Evolution 操作是新增列。这类能力在数仓时代的数据湖如 Apache Iceberg 中已经具备了，不过新列仅支持空（Nullable）或指定默认值，读取历史文件时自动补充 Null 或默认值。容易想到这类 Evolution （新增列，规定默认值）只需要在元数据层次上表达（修改 Manifest）就能实现。那么 Lance 在这种基础能力的基础上进一步新增了回填 backfill 的支持。

- Column-level Append

针对新增列的场景，直接为所有的 Fragment 各追加一个包含新列的 Data File 即可。

读取时，把 Fragment 下的各个 Data File 按 **Row Offset** 在内存中对齐合成表的同一条记录，这要求同一个 fragment 的所有文件行数相等。

- Column-level Rewrite

类似 Column-level Append，新增新的 Data File，表示写入的新数据，再在元数据DataFile.fields中标记旧的 Data File 的对应列为-2（墓碑标记）.

- Delete Column / Rename Column / Alter Order

纯元数据操作，底层都是基于各个列拥有一个始终不变的 Field ID。只需要在 Manifest 层修改元数据。

## Index

Lance 的索引分 3 种：

  - Scalar Indices：用于标量数据类型查询

  - **Vector Indices**

  - System Indices：辅助结构

索引的一些特点：

  - 索引文件本身不可变，和特定的 manifest 文件绑定

  - 存放在单独的 _indices/{UUID}目录

  - 按需、渐进加载

### **Index Segments**

- 索引建在列上，比如 id_idx 对应 id 列

- 每个索引由多个 Segment 构成，每个 Segment 覆盖若干个 Data Fragment

- 所有段加起来不必覆盖所有 fragment，有索引的部分经过索引查询，没索引的部分可以全扫

![Lance 技术分享图 13](assets/lance_13.png)

### Creating and Updating

1. 写入新的索引文件进目录 _indices/{UUID}

2. 准备索引元数据IndexMetadata （在 manifest 内）

    1. uuid 目录名

    2. name 逻辑索引名，多个段共用同一个 name 就属于同一个索引

    3. fragment_bitmap 是这个段覆盖的 fragment id 集合

3. Commit

> 考虑简单的更新操作，改变某些行的name列的值，此时索引文件里存的还是旧值，继续用会返回错误结果。Lance 的处理是从所有包含这些被修改列的 segment 的 fragment_bitmap 去除对应的 fragment id，这样这些列的向量检索会自然回退到暴力搜索。

# Q&A

## 1. Object Store 是对象存储吗？它和 HDD 有什么关系？

**Object Store 指对象存储系统**，也常写作 Object Storage，常见服务有 Amazon S3、阿里云 OSS、腾讯云 COS。它把数据作为一个个对象保存，每个对象包含数据本身、元数据，以及用于定位它的名称（key）。一张图片、一段视频或一个 `.lance` 文件，都可以作为一个对象保存。

例如，`s3://my-dataset/images/cat.jpg` 中，`my-dataset` 是存储桶（bucket），`images/cat.jpg` 是对象的 key。程序通过网络接口指定 bucket 和 key，就能访问对应的数据；对象具体放在哪台服务器、哪块硬盘上，由存储系统管理。

**HDD 是机械硬盘，与对象存储属于不同层次：**

- **HDD、SSD 是存储硬件**，回答的是“底层用什么设备保存数据”。HDD 用旋转磁盘保存数据，SSD 用闪存保存数据。
- **对象存储是一种组织和访问数据的方式**，回答的是“系统怎样向使用者提供数据”。它将数据组织成对象，对外提供按 bucket 和 key 读写的接口。

一个对象存储系统可以由多台服务器和大量 HDD 搭建，也可以使用 SSD；同一类 HDD 也能用于普通文件系统。因此，HDD 本身不等于对象存储。这里一般称为“对象存储”，不叫“面向对象存储”。

原文“数据几乎一定存储在廉价的 Object Store 上”的意思是：当多模态数据达到 PB 级时，为了控制成本，通常会选择单位容量成本较低、容量容易扩展的对象存储。其单次读取需要经过网络和服务端处理，延迟通常高于本地 SSD，因此 Lance 需要考虑减少请求次数、只读取需要的数据等问题。“几乎一定”是在概括常见选择，并不表示技术上必须使用对象存储。
