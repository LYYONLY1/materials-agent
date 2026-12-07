# 材料计算 Agent

一个本地材料计算工作台。以铜为例，可以用自然语言发起研究请求，审阅并批准计划，再对铜结构做几何优化、用最终结构复算单点能量，最后下载带资料引用和来源实验的报告。

[铜结构计算示例](docs/copper-workflow.md) · [铜实验报告 CSV 样例](docs/copper-report-example.csv) · [其他项目](docs/projects.md) · [开源依赖与代码参考](docs/open-source-references.md)

另有一个[模拟 Fab 设备告警与交接班示例](docs/fab-alarms.md)，展示如何把结构化事件查询和带来源的规程检索结合起来。

## 运行

需要 Python 3.11 或更新版本，以及 [uv](https://docs.astral.sh/uv/)。

```sh
uv sync --locked
uv run --locked uvicorn materials_agent.api:app --host 127.0.0.1 --port 8000
```

打开 [结构实验室](http://127.0.0.1:8000/) 可以直接用铜、铝或镍样例，也可以导入自己的 XYZ。[研究 Agent](http://127.0.0.1:8000/agent) 可以先查资料，再由用户确认是否提交计算。本地试用无需模型密钥。

![结构实验室中完成的 Cu4 几何优化和三维结构](docs/media/copper-relaxation.png)

要复算，下载所需结构，在「导入结构」中选取该 `.extxyz` 文件，再提交单点能量计算。普通 XYZ 使用表单中的立方边长。extxyz 保留 `Lattice` 和逐轴 `pbc`，输入中的附加属性不会作为计算结果使用。也可导入单结构 CIF 或带显式元素名的 POSCAR。CIF 默认要求全占位，用户可选择用最高占位元素填满存在部分或混合占位的位点。预览会标出近似处理。普通 XYZ 的 API 还接受 `lattice`（三个笛卡尔晶格矢量）和 `pbc`（三个布尔值）。

展开「结构变换」可依次添加超胞、应变、置换、空位、晶面和吸附原子操作。原子索引从 0 开始，针对上一步生成的结构。吸附位置按表面的两个面内分数坐标和距最上层的高度指定。提交任务时会记录原始结构摘要、变换顺序和派生结构摘要。

在结构实验室的「相对能量」区域，选取同一 ASE 版本已完成的 EMT 能量任务。吸附能使用吸附后结构、洁净表面和孤立吸附物。单空位形成能使用缺陷结构、同晶格完整超胞和移除元素的纯相体相参考。表面能适用于两侧等价的表面，每种元素的化学势取对应纯相参考的每原子能量。结果列出公式和各参考任务，可沿链接回查原始总能量。

选择「短程分子动力学」可运行 NVE（Velocity Verlet）或 NVT（Langevin）。温度用于初始化动量，NVT 还把它用作恒温器目标。固定种子可复现实验。结果显示温度、总能量和去除质心漂移后的均方位移，可逐帧下载结构或导出时间序列 CSV。全周期晶胞另提供后半程的径向分布函数。NVE 报告每原子最大总能量漂移。短轨迹的均方位移用于观察运动，定量扩散系数需要验证长时线性区间。

全周期动力学结果还可切换到「多时间原点均方位移」，在选定滞后区间拟合扩散系数。只有正斜率、线性度和前后半段斜率一致性通过检查才给出探索性估计。选择「弹性张量」或「谐振模式」可分别按两种应变或位移幅度计算并导出 CSV。弹性是固定分数坐标的应力响应，振动是输入晶胞的 Γ 点有限位移模式。使用已收敛结构可减少初态应力或残余力的影响。

也可在结构实验室的结果区点「用最终结构计算单点能量」，或在同一个浏览器标签页的研究 Agent 中输入「用刚才优化后的铜结构算单点能量」。多个匹配实验会先列出供选择。确认后使用该实验的最终结构，计算结果可以点回来源实验。排队中和执行中的实验可在两个页面取消。

可在实验结果中点「固定为会话当前结构」，然后对研究 Agent 说「用当前结构算单点能量」。也可把完整任务 ID 放进请求，并指定「初始结构」或「最终结构」。研究 Agent 的「会话历史」可打开之前的运行、清除当前结构或开始新会话。

研究 Agent 的「项目偏好」可保存或清除当前界面的默认后端、回答策略及审批选项。等待补参数或审批时可展开「修订当前计划」。保持请求不变时，已经补齐的材料和计算类型会带到新版本。任何新计算版本都需再次审批，从会话历史打开旧版可以跳到新计划。

在结构实验室选择「体积扫描与状态方程」，或对研究 Agent 说「用刚才优化后的铜结构算平衡晶格常数和体模量」。默认在初始体积的 ±8% 内做九个 EMT 单点，保持分数坐标，使用 Birch–Murnaghan 方程拟合。可下载全部测点 CSV 和实际算过的最低能量采样结构。只有扫到极小值且拟合有效时才报告平衡体积、平衡晶格常数和体模量。

固定会话结构后，可以说「用它算每原子能量」。会话中完成状态方程扫描后，也可以说「用上一批第二个算每原子能量，单位 meV/atom」，数字对应扫描测点顺序。计算支持 eV/atom、meV/atom 和 kJ/mol，结果同时保留以 eV 表示的总能量。「如何算铜能量」会查询资料。「取消任务」使用当前会话中的活动任务，也可以附上任务 ID。启用人工审批时，取消也需确认。

在研究 Agent 输入「先查几何优化资料，用当前结构优化、复算单点能量、比较并导出报告」，点击「生成多步计划」。结构来自会话固定实验或指令中的来源任务 ID。可在编辑区调整步骤参数及其引用，再点击「批准并运行计划」。计划中的 ASE 计算沿用结构实验队列，依赖步骤只在上游完成后执行。此示例对照优化结构的最终能量和同一结构的单点能量。报告完成后可以下载，刷新页面可继续查看同一计划。

计划中的优化达到步数上限时，会显示残余力和收敛阈值。可批准从末步结构再优化一次、明确接受末步结构，或停止该步骤。续算从原任务保存的坐标启动新任务，沿用原势函数、收敛阈值和约束。结构来源缺失时可选择替代任务，计算后端不可用时可在修复后重试一次。相关下游步骤等待处理结果，原实验始终可回查。

批准计划前可核对候选结构数、计算次数、模型调用上限和本地资源。暂停会暂缓派发及领取新计算，已经开始的计算可正常结束。可跳过等待中的步骤，依赖该步骤的任务会阻塞。追加步骤需核对并批准新预算，也可以引用已经完成的实验。

研究计划的报告步骤支持核验数值结论和原文摘录。数值结论在 `claims` 中填写计算步骤 `experiment`、CSV 数据集 `dataset`、测点 `point`、字段 `field`、数值 `value` 和单位 `unit`。摘录在 `quotations` 中填写资料 ID `evidence_id` 和原文 `excerpt`，并指定报告的资料步骤。核验失败时，计划显示具体任务、字段或证据 ID。成功报告可沿结论链接回查原始 CSV。

已批准的多步计划可在「流程模板」区保存。把参数 JSON 里的 `sources` 换成其他已完成实验的任务 ID，即可用相同步骤处理新的材料。计算参数可选择势函数，或修改优化阈值等设置，后端使用当前研究计划支持的 ASE。生成草案后可重新编辑和审批。修改、复制、回滚都保留历史版本，既有运行可打开创建时所用的模板版本。

在一条体积扫描指令里列出多个来源任务 ID，即可生成同一批次。计划并发可设为 1–4，本地实际并发受 `MATERIALS_WORKER_SLOTS` 限制，默认 2。计算步骤的 `priority` 可设为 −10 到 10，高值先领取，仅调度依赖已完成的步骤。遇到失败时可继续执行独立任务，或停止派发新计算。失败项可单独批准重试一次，沿用原输入并保留失败记录。累计计算时限包含队列自身的自动重试。

选择几何优化时，可展开「优化参数」调整收敛阈值、最大步数和 BFGS/FIRE。固定晶胞时可指定固定原子，也可启用保持立方形状的等比例晶胞弛豫。晶胞模式按含晶胞自由度的最大广义力判断收敛，并记录静水压力。任何优化都可逐步预览并下载该步结构。

## 项目实现

- **材料计算**。用 ASE 的 EMT 经验势计算能量和受力，并用 BFGS 或 FIRE 优化结构。铜晶胞样例在固定晶胞模式下优化 6 步，最大原子受力从约 1.11 降至 0.0107 eV/Å。可用 3Dmol.js 查看结构，导出 extxyz 和逐步 CSV。
- **证据核验**。回答会保留检索出处。核验模式检查引用 ID 及所引原文，失败时换一种检索策略再查一次，资料仍不足就拒答。
- **任务恢复**。LangGraph 保存审批前后的运行状态，SQLite 保存后台任务和事件。重复提交会复用任务，执行进程中断后可以重新领取。页面通过 SSE 更新进度，断线后按事件 ID 补读。
- **优化断点**。Worker 定期续租。BFGS 和 FIRE 每完成一个优化步，会保存结构、优化器状态和已完成的轨迹。因中断重试时会核对原始结构、势函数、方法参数和 ASE 版本，从最后完整的一步继续，沿用原最大步数。结果和报告会写明恢复的步数。
- **取消与重试**。等待中取消会移出队列，运行中取消会终止本地进程。超时和可恢复的暂时故障最多重试一次，输入错误直接报告。几何优化到达步数上限时保留已得到的轨迹，并标记未收敛。QE 未收敛会保留原始输出。

目前是单机实现。结构实验支持 7 种金属和最多 128 个原子。单点计算和固定晶胞内的原子优化支持非正交晶胞及逐轴周期条件。体积扫描和晶胞弛豫使用全周期立方晶胞。默认使用离线路由，提供可配置的 Chat Completions 适配器。启动后可访问 [API 文档](http://127.0.0.1:8000/docs)。

模型接入读取 `MATERIALS_MODEL_BASE_URL`、`MATERIALS_MODEL_API_KEY` 和 `MATERIALS_MODEL_NAME`。默认使用工具调用。若服务端支持 JSON Schema 输出，可设置 `MATERIALS_MODEL_CAPABILITIES={"tool_calling":false,"structured_output":true}`。设置 `MATERIALS_MODEL_MODE=offline` 可显式禁用模型调用。模型路由遇到超时、限流或无效输出时转入本地资料查询；生成回答失败时选用本地证据摘录。已有结构的复算沿本地规则进入原有审批。运行页展示实际路由和回退原因，追踪 JSON 保存模型名、返回的版本及提示模板摘要。

结构实验默认用 EMT，也可为纯铜选择 Morse 配对势。Morse 使用 Girifalco–Weizer 的铜参数和 ASE 平滑截断，结果会记录所用参数。MACE 单点和几何优化可选，需在服务的 Python 环境安装 `mace-torch`，并将 `MATERIALS_MACE_MODEL` 指向可信的本地模型。任务会记录包版本和权重摘要，重跑前复核。研究 Agent 引用已有结构时，可通过「修订当前计划」更换势函数并重新审批。

对一个已完成的立方晶胞实验，可用 `python -m materials_agent.cli screen <任务ID> --strains -5 -2 0 2 5 --review-budget 3 --potential mace` 查看等比例应变筛选草案。加 `--approved` 后提交独立候选，用 EMT 初筛，再根据已复核误差和应变覆盖挑选下一项。返回各任务 ID、选样顺序和失败记录。选样的不确定度是启发式估计。用 `screen-benchmark <结果JSON> --review-budget 3` 对同一组 `percent`、`low_energy_ev`、`high_energy_ev` 记录比较策略和随机选样。

给已审批的筛选命令加 `--batch-dir var/screen-runs/copper-001`，可在客户端中断后用同一条命令继续。批次目录内的 `screening.json` 会在提交前保存批次及选样记录，随后保存任务 ID。每个新批次使用独立目录。基准报告同时给出最低点命中率和所选最低能量到全量最低能量的差值。对于原子数相同的一组候选，加 `--atom-count 4` 可输出 `meV/atom`，用 `--trials 200` 固定随机抽样次数。

用保存的批次离线导出候选表和结果页：

```powershell
python -m materials_agent.cli screen-report var/screen-runs/copper-001/screening.json --output screening.csv
python -m materials_agent.cli screen-report var/screen-runs/copper-001/screening.json --format html --output screening.html
```

CSV 每个候选一行，包含应变、结构摘要、初筛和复核能量、任务 ID、复核顺序与最佳标记。HTML 可直接用浏览器打开，按轮解释为何入选，并列出阶段进度、待查询任务和失败项。新版批次保存当时的选样规则和分数，历史批次可直接导出已有记录。用 `python -m materials_agent.cli structure <review_task_id>` 可取回已复核候选的结构。

筛选批次记录势函数签名。运行或恢复时，如果 MACE 权重或计算版本变化，旧批次会暂停，新环境可用新的批次目录启动。尚未完成且已经开始计算的旧版批次可以导出，继续筛选需要新目录。基准也报告直接选取 EMT 能量最低的若干项的命中情况与能量差。

单空位铜基准从 2×2×2 FCC 超胞移除一个原子，在 −6% 到 +6% 应变下生成 13 个 31 原子候选，以全量 MACE 复算作参考。四项预算下，自适应策略和 EMT 最低能量基线都命中 0% 应变的最低点。200 次固定种子随机选样的命中率为 30%，平均能量差为 9.92 meV/atom。可以用 `uv run --locked python -m materials_agent.cli screen-benchmark evals/screening-copper-vacancy.json --atom-count 31 --review-budget 4 --trials 200` 重放选样。[候选能量](evals/screening-copper-vacancy.json)

32 原子 Cu–Ni 算例同样扫描 13 个应变点。复核预算为 2 时，EMT 最低能量策略命中全量 MACE 的最低点，自适应策略的能量差为 2.97 meV/atom，随机选样在 200 次试验中命中 15.5%。预算增至 3 或 4 时，两种策略都命中。预算只有两次时，把一次复核用于覆盖另一个应变方向可能错过最低点。[算例数据和复现步骤](docs/copper-workflow.md#cu-ni-筛选对照)

在终态任务上展开「下载实验报告」可导出 HTML、Markdown、数值 CSV 和参考资料 BibTeX。报告包含实际方法、参数、结果和适用范围。数值用任务、数据集、测点和字段定位，HTML 能量曲线标出对应 CSV 字段。通过研究 Agent 检索后提交的任务还会带上审批时保存的资料来源。

有运行快照的实验还可下载 ZIP 复现包。包中保存实际计算输入、可用的初末结构和轨迹、运行日志、依赖快照、势函数参数和逐文件 SHA-256。在结构实验室展开「导入复现包」即可校验并查看重建的输入；导入只读预览。勾选实验表单的结果复用选项后，输入、势函数、数值精度和环境一致的已完成 ASE 结果可从缓存读取，成功事件保留来源实验。旧实验的报告和结果仍可读取，运行环境快照从新执行开始记录。

在结构实验室可点优化曲线或动力学时间点定位到对应结构帧，也可用轨迹滑块查看并下载。当前帧有原子力数据时可显示力箭头及其比例。「前后叠加」用不同颜色展示两套笛卡尔坐标。在「曲线与多实验对照」中可叠加同类几何优化或体积扫描，查看每条曲线的方法和条件，切换能量或受力单位，并导出保留原始单位的测点与每原子力分量 CSV。

打开任一实验的「实验谱系与笔记」，可追溯来源、派生和研究 Agent 的资料链接，也可以通过实验链接登记对照。标签、备注和研究结论保存在本机数据库中，并随 HTML 与 Markdown 报告导出。对照关系可从两边查看。

### CLI、Python 与 MCP

服务启动后，可用 `python -m materials_agent.cli --help` 查看命令。常用入口有 `plan`（只预览）、`start`（创建需确认的运行）、`run`（查看审批状态）、`resume`（提交明确选择或审批）、`wait`（等任务结束）及 `export`（导出报告）。Python 可通过 `with MaterialsClient() as client:` 使用同一组接口。

MCP 通过 `python -m materials_agent.mcp_server` 启动。使用与应用相同的 `MATERIALS_DATA_DIR` 可读取任务与结构。另设 `MATERIALS_API_URL` 指向应用服务，可预览计划、跟踪运行、导出报告或请求审批。MCP 发起审批后会返回审阅链接，计算批准沿用研究 Agent 页面。

调用 `GET /api/tools` 可获取研究工具的模型函数描述、输入输出、单位和前置条件。向 `POST /api/tools/validate` 提交工具名 `name` 和参数 `arguments` 可在执行前校验。校验可以返回缺失的结构字段、不支持的单位或不可用的结构来源。通过校验后仍由目录标注的 API 提交或读取。

从运行记录或实验执行记录打开「追踪 JSON」，可以沿会话、运行和工具编号找到后台任务和产物 SHA-256，并分别查看检索、模型、排队和计算耗时。模型 token 采用供应商报告的用量。估算费用单独显示，可用 `MATERIALS_TRACE_RATES` 设置币种、各模型每百万输入和输出 token 单价及每小时本地执行槽单价，例如 `{"currency":"USD","worker_slot_hour":0.36,"models":{"local-model":{"input_per_million":1,"output_per_million":2}}}`。缺失用量或单价时，相应估算为空。

服务运行时，通过 `python -m materials_agent.benchmark --requests 40 --concurrency 4 --workflow-runs 5 --output var/baseline.json` 记录检索接口和固定的已审批 ASE 铝优化基线。报告包含分阶段 p50、p95、环境版本和单次追踪记录。

运行 `python -m materials_agent.evaluation --agent --out var/agent-evaluation.json` 可在临时数据库离线跑固定对话。报告分别统计场景达标率、任务成功率、错误工具率、重复提交和越过审批次数。故意制造的持续超时可通过场景验收，同时记为任务失败；报告保留对应的请求、运行状态和任务事件。

在工作台的执行记录里打开“纠正路由”，选择期望操作并填写说明后可导出 JSON。用 `python -m materials_agent.evaluation --agent --route-cases <文件> --out var/agent-evaluation.json` 离线重跑，对照原路由、当前路由及计划、工具契约和提示版本。回放使用离线规划器，只重算路由，带历史结构或会话引用的请求需要相应的数据才能复现。CI 使用 `evals/route_regressions.json` 中的固定用例。

将资料放入服务数据目录下的 `knowledge/`，或用 `MATERIALS_KNOWLEDGE_DIR` 指向已有目录。支持 Markdown、纯文本笔记、带文本层的 PDF、Zotero CSL JSON 和结构数据集 CSV。CSV 使用 `title,formula,description,version` 四列，可附 `url`、`doi` 和 `date`。JSON 条目支持 `title`、`abstract`、`DOI`、`URL` 和 `issued`。匹配到 PDF 时可直接打开命中页。

启动时扫描资料。“项目资料”中的“更新资料索引”可在服务运行中扫描文件，并显示重建及复用数量。“从索引移除”会排除当前内容版本，并保留磁盘原件。给各项目设置各自的数据目录即可使用独立索引。

在“材料属性筛选”中可按元素、化学式、空间群、物性、单位、方法、温度和条件过滤。结构化条目支持同名字段，数值建议用字符串 `value` 保留有效数字，可用 `reference_state` 标注参考态。可选定来源进行数值核验。温度、方法或参考态有差异的数值会连同出处和条件并列显示。

可选的向量检索在服务环境安装 `sentence-transformers`，并把 `MATERIALS_EMBEDDING_MODEL` 指向带 safetensors 权重的本地 Sentence Transformers 模型目录。在项目资料选择“融合本地向量”或“融合并逐句重排”即可使用。用 `python -m materials_agent.evaluation --modes bm25 hybrid fused reranked --out var/retrieval-comparison.json` 比较四种方式。

运行 `python -m materials_agent.evaluation --science --out var/science.json` 可检查 EMT 和 Morse 的平移与置换不变性、力的有限差分、能量单位和参考值。加 `--baseline evals/scientific_baseline.json` 可和 CI 使用的 ASE 3.26.0 基线对比，也可指定自己的旧报告。报告按方法给出能量与力分量绝对误差的 p50、p95 和最大值，异常保留输入结构及原子索引。参考点采用 ASE 3.26.0 的直接 EMT 结果和 Morse 双原子解析结果。 [ASE EMT 文档](https://ase.gitlab.io/ase/ase/calculators/emt.html) · [Girifalco–Weizer 原文](https://journals.aps.org/pr/abstract/10.1103/PhysRev.114.687)

### 备份与恢复

每个数据目录同时由一个服务进程使用。停止服务后运行以下命令，可备份任务、笔记、检查点和数据库里保存的计算产物，并恢复到新建或空目录。外部知识库和赝势目录需分别备份。运行清理命令时，默认只检查引用，`--apply` 才会删除已结束、未被引用且没有笔记的任务。

```sh
python -m materials_agent.maintenance --data-dir var backup experiment-backup.zip
python -m materials_agent.maintenance --data-dir restored restore experiment-backup.zip
python -m materials_agent.maintenance --data-dir restored prune <task-id>
```

### 浏览器端到端演示

安装 Chromium 后，一条命令启动临时本地服务，在浏览器导入铜结构、优化、重新导入最终结构复算，并保存 HTML、CSV、extxyz 和验收摘要。演示用离线规划器，浏览器拦截所有外部请求。

```sh
uv run --locked --with playwright==1.57.0 python -m playwright install chromium
uv run --locked --with playwright==1.57.0 python -m materials_agent.browser_demo --output var/copper-demo
```

Windows 已有 Edge 时可加 `--browser-channel msedge`，无需另装 Chromium。输出目录必须为空。任务和检查点保存在输出目录的 `data` 中。如需重新打开报告中的本地任务链接，可用该目录作为 `MATERIALS_DATA_DIR`，按 `verification.json` 中的端口启动服务。GitHub Actions 在 Linux 和 Windows 保存报告及 pytest 的 JUnit 结果。

「Quantum ESPRESSO」面板从实验设置中的晶胞导出 `pw.in`，支持独立于 EMT 的元素、赝势文件名、k 网格、截断能、自旋和 SOC。导入 `pw.x` 文本输出可查看电子收敛、作业结束标记、总能量和费米能，并导出已打印的 k 点本征值。能带计算还会在 CSV 中给出路径累计倒空间距离。

本地提交需要将 `pw.x` 加入 PATH 或在 `MATERIALS_QE_PW` 指定可执行文件，并用 `MATERIALS_QE_PSEUDO_DIR` 指定 UPF 目录。在面板勾选确认后，SCF 使用实验队列及取消按钮。任务记录 UPF 摘要，每次运行都会核对并复制已确认的文件，执行时限 90 秒。结果区可下载已保存的原始输出。也可导出输入到自己的 QE 环境运行，将输出导回面板。

DeePTB 后处理使用 `python -m materials_agent.cli tb-bands basis.json hamiltonians.h5 kpoints.npy --overlap overlaps.h5 --reference bands-reference.npy`。基组 JSON 包含行矢量 `cell_angstrom`、按原子排列的 `atoms`（每项包含 `element` 和有序 `orbitals`）、`index_base` 和可选帧号 `frame`。HDF5 的帧组保存 `i_j_Rx_Ry_Rz` 块。能量使用 eV，k 点使用分数倒坐标。参考能带与输出逐点对比。

正交模型可用 `python -m materials_agent.cli tb-ohc basis.json hamiltonians.h5 operator.npy --fermi-ev 0 --eta-ev 0.001 --grid 8 8 8 --grid 12 12 12`。按基组顺序提供厄米的固定 `L/ℏ` 矩阵。结果记录算符摘要、Kubo 符号约定及每档网格的 `(ℏ/e) S/cm`。非正交模型可求能带，OHC 需要另行处理相应速度及轨道算符。

### 项目共享

每个共享项目运行一个服务，用各自的 `MATERIALS_DATA_DIR`。设置 `MATERIALS_ACCESS_FILE` 启用成员登录。配置包含项目标识 `project_id`、实际 HTTPS 地址 `public_origin`、等待和运行的任务总上限 `max_active_tasks`，以及以成员名为键的 `members`。成员记录包含 `role` 和 `token_sha256`。用 `secrets.token_urlsafe(32)` 生成独立令牌，配置只保存令牌的 SHA-256。浏览器从实验链接登录，CLI 和 MCP 可用环境变量 `MATERIALS_API_TOKEN` 提供令牌。只读成员的角色为 `viewer`，有提交权限的角色为 `member`。

协作配置中的 `permissions` 可独立设置 `external_files`、`external_tools`、`model_context` 和 `task_submission`。外部目录、远程计算和模型上下文默认关闭，当前项目的 `knowledge/` 仍能离线检索。可通过 `max_request_bytes` 进一步限制请求正文。缺省启动不启用共享登录，适用于回环地址上的本机离线使用。

用 `docker build -t materials-agent .` 构建镜像。离线容器可用 `docker run --rm -p 127.0.0.1:8000:8000 -v materials-data:/data materials-agent`。共享项目为每个容器分配单独数据卷、只读配置挂载和 HTTPS 入口。`GET /api/health` 用于探活。

### 远程 ASE

本机仍是默认执行位置。共享项目开启 `permissions.external_tools`，本机服务可设置 `MATERIALS_ALLOW_NETWORK_TOOLS=1`。将 `MATERIALS_REMOTE_CONFIG` 指向可信的 JSON 文件，设置 `host`（SSH 主机或 `user@host`）、`known_hosts`（主机公钥文件）、远端绝对路径 `work_root` 和远端解释器 `python`。可选 `port`、`identity_file`、`queue_wait_seconds`。远端需要从指定解释器可导入同一版本的 `materials_agent`。默认使用 SSH 密钥和严格的主机公钥验证。远端已安装 Slurm 客户端时，可在配置打开 `slurm`。

结构实验室会显示可用执行位置与资源输入。SSH 使用线程环境变量并限制实际运行时间。Slurm 通过 `sbatch` 请求线程、内存和时间，并通过 `scancel` 取消。界面可读取远端作业 ID、目录和日志游标。取消请求在传输中断时保留，重连后继续发送。远程实验不使用本地结果缓存或本地复现包。恢复作业时应保持连接配置与公钥文件一致。

```sh
uv run --locked pytest -q
```
