# 模拟 Fab 设备告警与交接班查询

输入设备编号、告警码和班次，查询本班告警时间线、上一班工单及适用规程。设备、告警、工单和规程均为虚构数据，演示在命令行离线运行。

在仓库根目录运行以下命令，输出为 JSON。样例数据见 [fab_alarms.json](../evals/fab_alarms.json)。

```sh
uv run --locked python -m materials_agent.cli fab-alarm evals/fab_alarms.json ALM-017 --shift DAY --device DEMO-01
uv run --locked python -m materials_agent.cli fab-alarm evals/fab_alarms.json ALM-017 --shift DAY
uv run --locked python -m materials_agent.cli fab-alarm evals/fab_alarms.json ALM-017 --shift DAY --device DEMO-02
```

- **查询明确设备。** `DEMO-01` 的白班共两次告警，分别为 08:00 和 08:35。时间线保留事件 ID。另一台设备的告警及 20:00 的记录均在查询范围之外。
- **同码时澄清。** 省略设备编号后，结果列出 `DEMO-01` 和 `DEMO-02` 的型号，请求补充设备编号。重新输入时带上 `--device`。
- **交接记录缺失。** `DEMO-02` 有一次告警和适用规程 `SOP-B-V1`，但缺少上一班工单。结果保留可验证的信息，同时标记需人工确认。
- **历史工单与现行规程不同。** `DEMO-01` 的上一班工单 `WO-101` 记录了使用台账 A。白班适用的 `SOP-A-V2` 要求使用台账 B，两份证据分别返回。当前处置以适用规程为依据。

事件按设备、告警码和班次时间做精确筛选，时间范围包含班次开始时间，截止于结束时间之前。示例按班次开始时刻判断规程版本，按相接的时间边界查找上一班。工单和规程先检查设备范围，再复用项目的本地知识检索，返回来源 ID 和摘录。适用规程缺失或版本重叠时提示人工核对。
