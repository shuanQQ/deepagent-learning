"""https://docs.langchain.com/oss/python/deepagents/permissions#composite-backends"""

from pathlib import Path
from tempfile import TemporaryDirectory

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, LocalShellBackend, StateBackend
from dotenv import load_dotenv
from langsmith import tracing_context


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    model = "deepseek:deepseek-flash"

    # LocalShellBackend 实现沙箱协议，但不提供系统隔离。
    with TemporaryDirectory() as directory:
        sandbox = LocalShellBackend(root_dir=directory, virtual_mode=True)
        memories_backend = StateBackend()
        composite = CompositeBackend(
            default=sandbox,
            routes={"/memories/": memories_backend},
        )

        # 1. 权限只作用于独立路由。调用模型时拦截命令执行和子任务。
        agent = create_deep_agent(
            model=model,
            backend=composite,
            permissions=[
                FilesystemPermission(
                    operations=["write"],
                    paths=["/memories/**"],
                    mode="deny",
                ),
            ],
            interrupt_on={"execute": True, "task": True},
        )
        print("1. /memories/** 创建成功")

        # 2. 未匹配独立路由，落到默认后端
        try:
            create_deep_agent(
                model=model,
                backend=composite,
                permissions=[
                    FilesystemPermission(
                        operations=["write"],
                        paths=["/workspace/**"],
                        mode="deny",
                    ),
                ],
            )
        except NotImplementedError as error:
            print(f"2. /workspace/** 创建失败（符合预期）：{error}")

        # 3. 同时覆盖独立路由和默认后端
        try:
            create_deep_agent(
                model=model,
                backend=composite,
                permissions=[
                    FilesystemPermission(
                        operations=["read"],
                        paths=["/**"],
                        mode="deny",
                    ),
                ],
            )
        except NotImplementedError as error:
            print(f"3. /** 创建失败（符合预期）：{error}")

        # 只有第一个 Agent 创建成功，可以实际调用 DeepSeek。
        with tracing_context(enabled=False):
            result = agent.invoke({
                "messages": [("user", "请只调用一次 write_file，将“你好”写入 /memories/demo.txt。"
                              "不要重试或调用其他工具，用中文报告工具返回的结果。")]
            })
        print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
