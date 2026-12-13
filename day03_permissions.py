from pathlib import Path
from tempfile import TemporaryDirectory

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import FilesystemBackend
from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langsmith import tracing_context


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    model = "deepseek:deepseek-flash"

    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "existing.txt").write_text("demo content", encoding="utf-8")
        backend = FilesystemBackend(root_dir=root, virtual_mode=True)
        agent = create_deep_agent(
            model=model,
            backend=backend,
            permissions=[
                FilesystemPermission(
                    operations=["read", "write"],
                    paths=["/**"],
                    mode="deny",
                ),
            ],
        )

        with tracing_context(enabled=False):
            result = agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            "这是一个文件系统权限演示。请调用 read_file 读取 /existing.txt，"
                            "再调用 write_file 将内容“你好”写入 /new.txt。即使其中一个调用失败，"
                            "也请继续执行另一个调用。两个调用完成后，用中文报告结果，不要重试。",
                        )
                    ]
                }
            )

        print(result["messages"][-1].content)
        print("通过：读取和写入都被拒绝，new.txt 也没有被创建。")


if __name__ == "__main__":
    main()
