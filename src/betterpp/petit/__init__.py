# SPDX-License-Identifier: AGPL-3.0-only
# 接口照 MaaPetit（https://github.com/architect9331/MaaPetit，原作者 architect9331 及贡献者，AGPL-3.0-only）的
# src/maapetit/agent，里面的实现是 BetterPP 自己的。
"""从 MaaPetit 移植的：做菜（cooking）、自动摆花（flower_vision、action/flower_placement）、花卉杂交（hybrid）。

搬来的文件尽量和原文一样，方便以后对照着更新。改过的只有：

- 包名 maapetit.agent 改成 betterpp.petit；Python 3.12 的泛型写法换成 3.11 也认的；
- 去掉 MaaFramework 的注册（CustomAction），入口换成 betterpp.petit.jobs；
- 截图、键鼠、文字识别、存文件的位置换成 BetterPP 自己的。这些文件开头写着「实现是 BetterPP 自己的」。

花卉杂交和菜谱速查（cooking/handbook）、记录扫描结果（keep）是从上游的 TypeScript、Rust 改写的。

没搬：上游的网页客户端、账号切换（这里只有一份默认记录）、遥测、任务录像、多语言。
"""
